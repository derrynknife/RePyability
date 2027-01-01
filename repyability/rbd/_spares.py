"""How many spares a component uses (#95): its replacements, counted over a
horizon from new, and in a replenishment lead time in the long run.

From new, those of a component whose repairs and planned replacements take no
time are its part's failures and replacements in a window, which
``maintenance._window_cost`` counts (``used_by``). The others are counted here.

A component is replaced at each failure and each preventive replacement: at the
end of each up time, the shorter of its life and its replacement age. It is
then down, for a repair time after a failure or a maintenance time after a
preventive replacement, and is back in service as new. So its cycles are
independent, and its replacements are followed one after another
(``_renewals``), from new and in a lead time in the long run: from a random
time, and before a replacement, which decides the fill rate of a stock
replenished one for one.

A Markov component's spares (``Chain``, UC-212) are its chain's moves from
a working state to a failed one, counted along the chain beside its state
(``_markov_chain.counts``), with no grid.

Two kinds of component are counted otherwise (#147), their replacements
falling on dates that a fleet's units have in common, so that in a lead time
those are counted together (``_on_dates``). From new each is alone:

- **Under block replacement every ``T``** (``Block``), a unit up at a block
  time is replaced there, and one down then (being repaired or replaced)
  is not. So a new unit's next replacement is at its failure, if that comes
  before the next block time, and at the block time otherwise. Each
  replacement's time follows from the one before, block interval by block
  interval (``_on_dates.from_new``); a repair or replacement still going on at
  a block time carries the next unit's start past it, as it does in the
  simulation. A unit dead on arrival fails at its start, on its own (#322).
  An end on a block time is just before it.
- **With hidden failures** (``Tested``), a unit is replaced at the test
  that finds it failed, however long the test and the repair then take, so
  the replacements fall on the tests, and their count is that of a
  discrete renewal process on them, from the chances of each cycle's
  length in tests: exactly, tested and renewed in no time, and from the
  cycle followed on a grid otherwise (#159). With tests that can miss a
  failure, but for every ``per``-th, which finds every one, a cycle depends
  on where the test that starts it falls in the full tests' period (its
  place): the replacements are a Markov renewal process over the places,
  counted the same way, with each test's place known from the first's.

A stock's values take in that a unit waiting for a spare makes no demand
(``SparesStock._held``): the counts above, as if the demand went on, are
reweighted by the share of the units still up at each number on order, a
finite source. That is exact for Poisson demand (``_constant_rates``, whose
counts are then Poisson in closed form) and an approximation otherwise. Units
on the same dates ask at one instant, which no share of a demand still going on
tells: theirs is taken as going on, which has them ask for more than they do.

``spares_demand`` and ``spares_stock`` here are the bodies of
``RepairableRBD``'s methods of those names, which call them.
"""

import dataclasses
import math
import warnings
from collections.abc import Mapping
from typing import (
    Any,
    Collection,
    Dict,
    Hashable,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import (
    _crews,
    _long_run,
    _markov_chain,
)
from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd import _on_dates, _renewals, _requirements, _tied_chain
from repyability.rbd._common import (
    _cdf,
    _fixed_length,
    _fleet,
    _fractions,
    _horizon,
    _safe_mean,
    _sf_values,
    _summed,
    _whole,
)
from repyability.rbd._durations import (
    MAX_COUNT,
    TOO_MANY,
    chances,
    time_of,
)
from repyability.rbd._hidden_life import (
    TestedLife,
)
from repyability.rbd._hidden_tests import check as check_tested
from repyability.rbd._model_utils import never_fails
from repyability.rbd._on_dates import (
    Block,
    Tested,
    at_tests,
    cycles,
    per_time,
    shares,
    takes_time,
)
from repyability.rbd._partial_maintenance import to_first_failure
from repyability.rbd._renewals import NEVER, Replacements
from repyability.rbd.results import (
    SparesDemand,
    SparesStock,
)
from repyability.utils.checks import (
    one_of,
)
from repyability.utils.wrappers import outside_level

#: Poisson chances are given up to the last above this.
_TAIL = 1e-12


class Chain(NamedTuple):
    """What a ``MarkovComponent``'s failures follow, each taking a spare:
    the ``rates`` between its states and those of them that are failures
    (``failing``); its states' chances at the start of a count, by its kind
    (see ``_failures``): its own start (``"new"``), the long run
    (``"random"``), and as a failure leaves it (``"arrival"``: the failures
    being stationary from one of them, there are as many before it in a time
    as after it); its long-run failures per unit ``time``; and whether it
    fails at the same rate from every state it works in (``constant``)."""

    rates: np.ndarray
    failing: np.ndarray
    begins: Dict[str, np.ndarray]
    rate: float
    constant: bool


def _chain(component) -> Chain:
    failing, steady = component._failing, component._steady
    entered = steady @ failing
    rate = float(entered.sum())
    each = component._failures[component._up > 0.0]
    return Chain(
        component._between,
        failing,
        {
            "new": component._start,
            "random": steady,
            "arrival": entered / rate,
        },
        rate,
        bool(np.ptp(each) <= 1e-9 * each.mean()),
    )


def rate(model) -> float:
    """A component's replacements per unit time in the long run: one over
    its mean cycle (for a ``Tested`` one, its mean cycle in tests times
    the test interval); for a ``Block`` one, the block replacement and the
    failures in a block interval over it, with repairs and block replacements
    in no time, and otherwise those of an interval in the long run
    (``_on_dates.per_time``); a ``Chain``'s its own."""
    if isinstance(model, Chain):
        return model.rate
    if isinstance(model, Tested):
        cycle = cycles(model)
        tests = float(shares(cycle) @ (cycle @ np.arange(cycle.shape[1])))
        return 1.0 / (model.interval * tests)
    if isinstance(model, Block):
        if takes_time(model):
            return per_time(model)
        counts = count(model, model.interval)
        failures = float(np.arange(len(counts)) @ counts)
        return (failures + 1.0) / model.interval
    return 1.0 / model.mean_cycle


def _found_by(model: Tested, end: float) -> np.ndarray:
    """The chances of 0, 1, 2, ... replacements from new at the tests before
    ``end`` (one at the end is outside it)."""
    tests = 0
    if end > model.first:
        tests = int(math.ceil((end - model.first) / model.interval - 1e-12))
    cycle = cycles(model)
    first = np.concatenate([[0.0], model.found(tests)])
    places = (model.position + np.arange(tests + 1) - 1) % len(cycle)
    return chances(at_tests(first, cycle, places))


def count(model, end: float) -> np.ndarray:
    """The chances of 0, 1, 2, ... replacements by ``end`` of a component new
    at 0. Those of one whose work takes no time are its part's in a window
    (``used_by``).

    Raises
    ------
    NotImplementedError
        If more than ``MAX_COUNT`` replacements are likely.
    """
    if end <= 0.0:
        return np.ones(1)
    if isinstance(model, Chain):
        return _failures(model, "new", end)
    if isinstance(model, Tested):
        return _found_by(model, end)
    if (
        not takes_time(model)
        and model.life is not NEVER
        and model.component is not None
    ):
        from repyability.maintenance._window_cost import used_by

        age = isinstance(model, Replacements)
        if age and end > MAX_COUNT * model.mean_cycle:
            raise NotImplementedError(TOO_MANY)
        constant = _constant_rates([model])
        if constant is not None:
            return _poisson(constant[0] * end)
        every = model.age if age else model.interval
        return used_by(model.component, every, age, end)
    if isinstance(model, Block):
        if model.interval < end:
            return _on_dates.from_new(model, end)
        # No date falls before the end: it is replaced as it fails alone.
        model = Replacements(
            model.life,
            model.repair,
            None,
            math.inf,
            math.nan,
            model.component,
            model.node,
        )
    return _renewals.from_new(model, end)


def _failures(model: Chain, begins: str, end: float) -> np.ndarray:
    """The chances of 0, 1, 2, ... failures of a ``Chain`` in a time, from one
    of its beginnings."""
    found = _markov_chain.counts(
        model.rates, model.failing, model.begins[begins], end, MAX_COUNT
    )
    if found is None:
        raise NotImplementedError(TOO_MANY)
    return found


#: What the spares counts say when a component can wait for a repair crew.
_SPARES_CREWS = (
    "the spares counts assume",
    "Count them by simulation: spares_demand(method='simulate').",
)
#: What the stock levels say then.
_STOCK_CREWS = (
    "the stock levels assume",
    "Choose them by simulation, over a window from new: "
    "spares_stock(method='simulate', horizon=...). Or leave out the limit "
    "(repair_crews=None), for the stock when a crew is always free.",
)


def _nested(rbd) -> list:
    """The nodes that are nested RBDs (sub-systems)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return [
        node
        for node, component in rbd.components.items()
        if isinstance(component, RepairableRBD)
    ]


def _spares_nodes(rbd, nodes, given: str = "nodes") -> list:
    """The components whose spares are counted: ``nodes`` (given in
    ``given``) checked, or every component but the nested RBDs, whose
    components are counted through their own models (see
    ``_sub_systems``)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if nodes is None:
        nested = _nested(rbd)
        return [node for node in rbd.components if node not in nested]
    chosen = list(dict.fromkeys(nodes))
    for node in chosen:
        _requirements._require_component(rbd, node, given)
        if isinstance(rbd.components[node], RepairableRBD):
            raise ValueError(
                f"Node {node!r} is a nested RBD: its spares are its "
                "components', which are counted as (node, component) "
                "with nodes left out, or by its own spares_demand."
            )
    return chosen


def _sub_systems(rbd, nodes, parts, method: str = "exact") -> list:
    """The nested RBDs whose components are counted too, each as ``(node,
    component)``: every one, when neither ``nodes`` nor ``parts`` is
    given. Counted through the sub-system's own models, which nothing in
    the diagram changes but its repair crews (refused, as for any
    component that can wait for one); by simulation, from the
    sub-system's own runs on the same seed, which nothing in the parent
    changes but a shutdown that pauses it or a maintenance group it is
    in (refused)."""
    if nodes is not None or parts is not None:
        return []
    nested = _nested(rbd)
    if method == "simulate":
        for node in nested:
            _require_uncoupled(rbd, node)
    return nested


def _require_uncoupled(rbd, node) -> None:
    """Raise if the parent changes sub-system ``node``'s own runs: a
    shutdown that stands it still, or a maintenance group (or a
    shutdown's early renewals) it is in."""
    from repyability.rbd import _shutdowns

    paused = any(stops for _, stops in _shutdowns.holding(rbd, node))
    if paused or node in rbd._member_group or node in rbd._outage_members:
        raise NotImplementedError(
            f"Node {node!r} is a nested RBD that "
            + (
                "a shutdown stands still"
                if paused
                else "is in a maintenance group or renewed at shutdowns"
            )
            + ", so its components' replacements are not those of its "
            "own runs: count the top-level components (nodes=...) by "
            "simulation, or its components with method='exact'."
        )


def _inner(rbd, key) -> bool:
    """Whether ``key`` names a sub-system's component, ``(node,
    component)``."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return (
        isinstance(key, tuple)
        and key not in rbd.components
        and len(key) == 2
        and isinstance(rbd.components.get(key[0]), RepairableRBD)
    )


def require_countable(rbd, long_run: bool) -> None:
    """Raise as ``spares_demand`` (``spares_stock``, ``long_run``) with
    no ``nodes`` would, before counting: the repair crews, each
    component's replacements and each sub-system's own."""
    _crews._require_unlimited_crews(
        rbd, *(_STOCK_CREWS if long_run else _SPARES_CREWS)
    )
    for node in _spares_nodes(rbd, None):
        _replacements(rbd, node, long_run)
    for node in _sub_systems(rbd, None, None):
        require_countable(rbd.components[node], long_run)


def _spares_parts(
    rbd, parts, across: bool = False
) -> Dict[Hashable, Tuple[Hashable, ...]]:
    """The parts whose spares are pooled (#183), ``{part: members}``,
    checked: each a collection of components (no nested RBD), a node
    in one part at most, a part's name no component's, and no two
    members in one common-cause group, whose shared causes replace
    them together. With ``across``, a member may be a sub-system's
    component, ``(node, component)``: its demand is independent of
    the other levels', so the part's count is their sum."""
    if parts is None:
        return {}
    if not isinstance(parts, Mapping) or not parts:
        raise ValueError(
            "parts must be a dict of part name: the components that use "
            f"it, e.g. {{'seal': ['seal1', 'seal2']}}; got {parts!r}."
        )
    out: Dict[Hashable, Tuple[Hashable, ...]] = {}
    owner: Dict[Hashable, Hashable] = {}
    for part, members in parts.items():
        if part in rbd.components:
            raise ValueError(
                f"Part {part!r} has the name of a component: name the "
                "part apart, as both can be counted."
            )
        if isinstance(members, (str, bytes)) or not isinstance(
            members, Iterable
        ):
            raise ValueError(
                f"Part {part!r}: give the components that use it as a "
                f"list, got {members!r}."
            )
        listed = list(members)
        _across_ok = across
        across_members = [
            m
            for m in listed
            if isinstance(m, tuple)
            and m not in rbd.components
            and m[:1]
            and m[0] in _nested(rbd)
        ]
        if across_members and not _across_ok:
            raise NotImplementedError(
                f"Part {part!r} names {across_members[0]!r}, a component "
                f"of the sub-system {across_members[0][0]!r}: a part "
                "pooling spares across "
                "levels is not counted yet. Count the sub-system's own "
                "parts with its own spares_demand or spares_stock "
                "(parts=...)."
            )
        twice = sorted(
            {repr(n) for n in listed if listed.count(n) > 1}, key=str
        )
        if twice:
            raise ValueError(
                f"Part {part!r} lists {', '.join(twice)} more than once: "
                "name each component that uses it once."
            )
        chosen = _spares_nodes(
            rbd,
            [m for m in listed if m not in across_members],
            f"part {part!r}",
        )
        for member in across_members:
            inner = rbd.components[member[0]]
            _spares_nodes(inner, [member[1]], f"part {part!r}")
            chosen.append(member)
        if not chosen:
            raise ValueError(f"Part {part!r} has no components.")
        for node in chosen:
            if node in owner:
                raise ValueError(
                    f"Node {node!r} is in parts {owner[node]!r} and "
                    f"{part!r}: its spares come from one shelf."
                )
            owner[node] = part
        for group in rbd._joint_groups:
            shared = [m for m in group.members if m in chosen]
            if len(shared) > 1:
                raise NotImplementedError(
                    f"Part {part!r}: {shared} are a common-cause group, "
                    "whose shared causes replace them together, so "
                    "their pooled demand is not the sum of independent "
                    "ones: count them apart."
                )
        out[part] = tuple(chosen)
    return out


def _spares_counted(
    rbd, nodes, parts, across: bool = False
) -> Tuple[list, dict, list]:
    """The components counted on their own (``nodes``, or every one
    but a nested RBD; none when only ``parts`` are asked for), the
    parts (see ``_spares_parts``, ``across`` levels too), and every
    component either counts, in order."""
    pools = _spares_parts(rbd, parts, across)
    chosen = [] if (nodes is None and pools) else _spares_nodes(rbd, nodes)
    if nodes is not None:
        for part, members in pools.items():
            both = [node for node in chosen if node in members]
            if both:
                raise ValueError(
                    f"Node {both[0]!r} is in nodes and in part {part!r}: "
                    "its spares come from one shelf, the part's or its "
                    "own."
                )
    counted = list(
        dict.fromkeys(
            [*chosen, *(m for members in pools.values() for m in members)]
        )
    )
    return chosen, pools, counted


def _replacements(rbd, node, long_run: bool = False):
    """What a component's replacements follow, for counting them
    exactly (see ``_spares``): a renewal process, a block schedule's
    (``Block``), a test lattice's (``Tested``) or a ``Chain``; raise
    if they are not counted exactly. ``long_run``: for the counts in a
    lead time, which need a demand that goes on."""
    simulate = (
        "choose its stock by simulation, over a window from new: "
        "spares_stock(method='simulate', horizon=...)."
        if long_run
        else "count its spares by simulation: "
        "spares_demand(method='simulate')."
    )
    _requirements._require_reliabilities(rbd, node)
    for group in rbd._joint_groups:
        if node in group.members and _tied_chain.built_here(rbd, group):
            with_others = (
                "tied to others by dependencies"
                if _tied_chain.is_tied(group)
                else f"in the common-cause group {list(group.members)}"
            )
            raise NotImplementedError(
                f"Component {node!r} is {with_others}, whose states decide "
                f"when it can fail: {simulate}"
            )
    rbd = _requirements._own_failures(rbd, node, simulate)
    if node in rbd._standby:
        if rbd._standby[node].key == "markov":
            return _chain(rbd.components[node])
        raise NotImplementedError(
            f"Component {node!r} is {rbd._standby[node].what}, whose "
            "units' "
            f"failures depend on each other: {simulate}"
        )
    if node in rbd._upgrades:
        raise NotImplementedError(
            f"Component {node!r} is upgraded at a time, from which its "
            "units have another life, which its replacements are not "
            f"counted across yet: {simulate}"
        )
    if node in rbd._inspection:
        return _tested_replacements(rbd, node, simulate, long_run)
    if node in rbd._restoring:
        return _served_replacements(rbd, node, simulate, long_run)
    schedule = rbd._preventive.get(node)
    if schedule is not None and schedule.plan is not None:
        raise NotImplementedError(
            f"Component {node!r} is replaced at the times of a plan "
            "(replace_at), not on a period, which its replacements are "
            f"not counted for exactly yet: {simulate}"
        )
    if schedule is not None and schedule.policy == "block":
        component = rbd.components[node]
        duration = schedule.duration
        return Block(
            time_of(component.reliability),
            time_of(component.time_to_replace),
            None if duration is None else time_of(duration),
            float(schedule.interval),
            component,
            node,
        )
    if schedule is not None and schedule.policy == "condition":
        raise NotImplementedError(
            f"Component {node!r} is replaced on condition, at "
            f"inspections on a calendar that do not renew it: {simulate}"
        )
    if schedule is not None and schedule.policy == "calendar":
        raise NotImplementedError(
            f"Component {node!r} is replaced on a calendar policy, at "
            f"times that depend on when each unit was put in: {simulate}"
        )
    if node in rbd._early_members:
        raise NotImplementedError(
            f"Component {node!r} is renewed early at the stops of its "
            f"maintenance group, which depend on the other members: "
            f"{simulate}"
        )
    if node in rbd._imperfect:
        raise NotImplementedError(
            f"Component {node!r} is repaired imperfectly "
            f"({_requirements._imperfect_phrase(rbd, node)}), so its "
            "replacements are "
            f"not a renewal process of lives as new: {simulate}"
        )
    component = rbd.components[node]
    life, repair = component.reliability, component.time_to_replace
    age = math.inf if schedule is None else float(schedule.interval)
    maintenance = None if schedule is None else schedule.duration
    if math.isinf(age):
        up = _safe_mean(life)
        fails = 1.0
    else:
        up = float(component.avg_replacement_time(age))
        fails = float(np.ravel(_cdf(life)(np.array([age])))[0])
    down = fails * _safe_mean(repair) + (1.0 - fails) * (
        0.0 if maintenance is None else _safe_mean(maintenance)
    )
    mean_cycle = up + down
    if long_run and not (0.0 < mean_cycle < math.inf):
        raise _no_long_run(node)
    lasts, work = time_of(life), time_of(repair)
    kept = None if maintenance is None else time_of(maintenance)
    length = _fixed_length(life)
    if length is not None and length <= age:
        # A life that is always as long is an age that every unit is replaced
        # at, and is on the grid: so one that ends just as the time counted to
        # does is outside it.
        age, lasts, kept = length, NEVER, work
    return Replacements(lasts, work, kept, age, mean_cycle, component, node)


def _served_replacements(rbd, node, simulate: str, long_run: bool):
    """A component that its planned tasks restore only partly: its
    replacements are at its failures, and at each task that replaces it (a task
    that restores it uses no spare); raise if they are not counted so."""

    def refuse(why: str) -> NotImplementedError:
        return NotImplementedError(
            f"Component {node!r} is restored only partly by its preventive "
            f"maintenance ({_requirements._restoration_phrase(rbd, node)}), "
            f"and {why}, with which its replacements are not counted: "
            f"{simulate}"
        )

    why = _requirements._served_blocker(rbd, node, False)
    if why is not None:
        raise refuse(why)
    component, schedule = rbd.components[node], rbd._preventive[node]
    takes: Optional[float] = 0.0
    if schedule.duration is not None:
        takes = _fixed_length(schedule.duration)
    if takes is None:
        raise refuse("its tasks take a time that varies")
    tasks = _requirements._served(rbd, node)
    try:
        lasts, age = to_first_failure(component.reliability, tasks, takes)
    except NotImplementedError as error:
        raise refuse(str(error)) from None
    mean_cycle = _long_run._maintenance_cycle(rbd, node, schedule)[1]
    cycle = _long_run._served_cycle(rbd, node)
    ends = cycle.failures + cycle.replaced > 0.0
    if long_run and not (ends and 0.0 < mean_cycle < math.inf):
        raise _no_long_run(node)
    kept = None if schedule.duration is None else time_of(schedule.duration)
    return Replacements(
        lasts,
        time_of(component.time_to_replace),
        kept,
        age,
        mean_cycle,
        None,
        node,
    )


def _tested_replacements(rbd, node, simulate: str, long_run: bool) -> "Tested":
    """A component with hidden failures: its replacements fall on its
    tests (see ``Tested``): exactly, tested and repaired in no
    time by tests that find every failure, or from its cycle on a grid
    when its tests or repairs take time or its tests can miss a failure
    (#159); raise if they cannot be counted so."""
    inspection = rbd._inspection[node]
    component = rbd.components[node]
    if long_run and never_fails(component.reliability) > 0.0:
        raise _no_long_run(node)
    first = float(inspection.offset or inspection.interval)
    interval = float(inspection.interval)
    if inspection.partial or _requirements._tested_kind(rbd, node) == "unit":
        # The replacements still fall on the tests that find failures,
        # whatever the tests and repairs take; with tests that can miss
        # a failure, a cycle depends on the place in the full tests'
        # period of the test that starts it (#159).
        instead = simulate[0].upper() + simulate[1:]
        check_tested(
            component.reliability,
            component.time_to_replace,
            inspection.duration,
            inspection.interval,
            node,
            instead,
        )
        unit = _requirements._tested_unit(rbd, node, any_kind=True)
        assert unit is not None
        # The full tests are at the offset and every full test's
        # interval from it: the first test is one, or the first after
        # 0, an interval on, is the one after it.
        position = 0 if inspection.offset else 1 % unit.per
        found_at, cycle = unit.renewals(first, position, instead)
        return Tested(first, interval, found_at, cycle, position)
    life = _requirements._tested_life(rbd, node) or TestedLife(
        component.reliability, inspection.interval
    )
    cycle = np.where(
        life.down[:-1] <= 0.5,
        np.diff(life.down),
        life.up[:-1] - life.up[1:],
    )
    model = component.reliability

    def found(tests: int) -> np.ndarray:
        # The unit new at 0 fails before the first test, or between two.
        times = first + interval * np.arange(tests)
        failed = np.clip(_cdf(model)(times), 0.0, 1.0)
        survive = np.clip(_sf_values(model.sf, times), 0.0, 1.0)
        before = np.concatenate([[0.0], failed[:-1]])
        alive = np.concatenate([[1.0], survive[:-1]])
        return np.maximum(
            np.where(before <= 0.5, failed - before, alive - survive),
            0.0,
        )

    return Tested(first, interval, found, np.maximum(cycle, 0.0))


def _no_long_run(node) -> NotImplementedError:
    return NotImplementedError(
        f"The life of component {node!r} may never end, or has no mean, so "
        "its demand has no long run: it has no stock level. "
        "spares_demand(horizon) counts its spares over a window."
    )


def spares_demand(
    rbd,
    horizon: float,
    *,
    nodes: Optional[Collection[Hashable]],
    fleet: int,
    method: str,
    mc_samples: Optional[int],
    seed,
    parts: Optional[Mapping[Hashable, Collection[Hashable]]],
) -> Dict[Hashable, SparesDemand]:
    """See ``RepairableRBD.spares_demand``."""
    end = _horizon(horizon)
    fleet = _whole("fleet", fleet)
    one_of("method", method, ("exact", "simulate"))
    chosen, pools, counted = _spares_counted(rbd, nodes, parts, True)
    # A sub-system's components, each as (node, component), from its own.
    nested = _sub_systems(rbd, nodes, parts, method)
    # A part's members in sub-systems, from the sub-system's own.
    inner = [key for key in counted if _inner(rbd, key)]
    top = [key for key in counted if key not in inner]
    if method == "simulate":
        runs = _simulated_replacements(
            rbd,
            end,
            top,
            10_000 if mc_samples is None else mc_samples,
            seed,
        )
        for node in dict.fromkeys(key[0] for key in inner):
            _require_uncoupled(rbd, node)
            own = _simulated_replacements(
                rbd.components[node],
                end,
                [key[1] for key in inner if key[0] == node],
                10_000 if mc_samples is None else mc_samples,
                seed,
            )
            runs.update({(node, c): row for c, row in own.items()})
        counts = {node: _fractions(runs[node]) for node in chosen}
        pooled = {
            part: _fractions(np.sum([runs[m] for m in members], axis=0))
            for part, members in pools.items()
        }
    else:
        _crews._require_unlimited_crews(rbd, *_SPARES_CREWS)
        models = {node: _replacements(rbd, node) for node in top}
        for node, c in inner:
            _crews._require_unlimited_crews(
                rbd.components[node], *_SPARES_CREWS
            )
            models[(node, c)] = _replacements(rbd.components[node], c)
        each = {node: count(model, end) for node, model in models.items()}
        counts = {node: each[node] for node in chosen}
        pooled = {
            part: _summed(each[m] for m in members)
            for part, members in pools.items()
        }
    out: Dict[Hashable, SparesDemand] = {}
    for node in rbd.components:
        if node in counts:
            out[node] = SparesDemand(
                _fleet(counts[node], fleet), end, fleet, method
            )
        elif node in nested:
            theirs = spares_demand(
                rbd.components[node],
                horizon,
                nodes=None,
                fleet=fleet,
                method=method,
                mc_samples=mc_samples,
                seed=seed,
                parts=None,
            )
            out.update({(node, key): v for key, v in theirs.items()})
    for part, number in pooled.items():
        out[part] = SparesDemand(
            _fleet(number, fleet), end, fleet, method, pools[part]
        )
    return out


def _simulated_replacements(
    rbd, horizon: float, nodes: list, mc_samples: int, seed
) -> Dict[Any, np.ndarray]:
    """How many times each of ``nodes`` was replaced in each of
    ``mc_samples`` simulations of ``[0, horizon)``."""
    from . import _event_loop

    montecarlo.check_count(mc_samples, False, "mc_samples")
    if horizon == 0.0:
        # Nothing is replaced in no time (as the exact count says).
        return {node: np.zeros(mc_samples, dtype=np.int64) for node in nodes}
    tally = _event_loop._run(
        rbd,
        horizon,
        set(),
        set(),
        "p",
        mc_samples,
        False,
        seed,
        replacements=True,
    )
    counts = np.array(tally.replacements, dtype=np.int64)
    column = {node: c for c, node in enumerate(rbd.components)}
    return {node: counts[:, column[node]] for node in nodes}


def _constant_rates(models: Iterable) -> Optional[List[float]]:
    """The failure rates of components replaced at a constant rate in no
    time, on no schedule (their demand is Poisson), or None if any is
    not: its life is not exponential from 0 (to 1e-12, at a spread of
    ages), its repair takes time, or it is block-replaced or tested."""
    rates = []
    for model in models:
        if not isinstance(model, Replacements) or not math.isinf(model.age):
            return None
        if float(np.ravel(model.repair(np.zeros(1)))[0]) < 1.0:
            return None
        mean = model.mean_cycle
        if not math.isfinite(mean):
            return None
        ages = mean * np.array([0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0])
        life = np.ravel(model.life(ages))
        if np.max(np.abs(life - (1.0 - np.exp(-ages / mean)))) > 1e-12:
            return None
        rates.append(1.0 / mean)
    return rates


def _memoryless(model) -> bool:
    """Whether a component's replacements come at a constant failure
    rate, on no schedule (whatever its repairs take): its life is
    exponential from 0 (as ``_constant_rates`` checks it), or each state it
    works in fails at one rate."""
    if isinstance(model, Chain):
        return model.constant
    if not isinstance(model, Replacements) or not math.isinf(model.age):
        return False
    ages = model.mean_cycle * np.array([0.01, 0.1, 0.5, 1.0, 2.0])
    life = np.ravel(model.life(ages))
    if not np.all((life > 0.0) & (life < 1.0)):
        return False
    # Exponential: the same scale -a / log(1 - F(a)) at every age.
    scales = -ages / np.log1p(-life)
    return bool(np.ptp(scales) <= 1e-9 * scales.mean())


def _poisson(mean: float) -> np.ndarray:
    """Poisson probabilities of ``0, 1, ...`` to a tail below ``_TAIL``."""
    from scipy import stats

    last = int(stats.poisson.isf(_TAIL, mean)) + 2 if mean > 0 else 0
    return stats.poisson.pmf(np.arange(last + 1), mean)


def spares_stock(
    rbd,
    lead_time: float,
    *,
    fill_rate: Optional[float],
    stockout_probability: Optional[float],
    nodes: Optional[Collection[Hashable]],
    fleet: int,
    parts: Optional[Mapping[Hashable, Collection[Hashable]]],
    mc_samples: Optional[int] = None,
    seed=None,
    emergency_time: Optional[float] = None,
    emergency_cost: Optional[float] = None,
) -> Dict[Hashable, SparesStock]:
    """See ``RepairableRBD.spares_stock``."""
    from repyability.rbd import _shelves

    tau = _horizon(lead_time)
    _shelves.emergencies(emergency_time, emergency_cost, tau)
    fleet = _whole("fleet", fleet)
    if fill_rate is None and stockout_probability is None:
        raise ValueError("Give a fill_rate, a stockout_probability, or both.")
    for name, target in (
        ("fill_rate", fill_rate),
        ("stockout_probability", stockout_probability),
    ):
        if target is not None and not 0.0 < target < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {target!r}.")
    chosen, pools, counted = _spares_counted(rbd, nodes, parts)
    _crews._require_unlimited_crews(rbd, *_STOCK_CREWS)
    nested = _sub_systems(rbd, nodes, parts)
    models = {node: _replacements(rbd, node, True) for node in counted}
    for part, members in pools.items():
        apart = {
            models[m].interval: m
            for m in members
            if isinstance(models[m], Block)
        }
        if len(apart) > 1:
            raise NotImplementedError(
                f"Part {part!r}: {list(apart.values())} are replaced on "
                "block schedules of different intervals, which keep step "
                "with each other, so their demands in a lead time are not "
                "independent: count them apart, or give them one interval."
            )

    def stocked(members: Tuple[Hashable, ...]) -> SparesStock:
        units = fleet * len(members)
        constant = _constant_rates(models[m] for m in members)
        exact = constant is not None and len(set(constant)) == 1
        if emergency_time is not None and not exact:
            whose = (
                f"Component {members[0]!r}"
                if len(members) == 1
                else f"The components {list(members)} that share a shelf"
            )
            refused = _shelves.why_none(rbd, members)
            raise NotImplementedError(
                f"{whose}: how often a shelf sends for an emergency order "
                "is worked out for units with one constant failure rate, "
                "replaced in no time and on no schedule. "
                + (
                    "method='simulate', with a horizon, runs the shelf for "
                    "the others."
                    if refused is None
                    else f"Nor is the shelf simulated here, as {refused}."
                )
            )
        sources: Optional[int] = units
        if constant is not None and exact:
            # The finite source exactly: Poisson at the units' summed
            # rate were the demand to go on, reweighted by those up.
            on_order = at_demand = _poisson(units * constant[0] * tau)
        else:
            on_order, at_demand, together = _on_order(
                [models[m] for m in members], fleet, tau
            )
            if together:
                # They ask for their spares at one instant, which no share
                # of a demand still going on tells: it is taken as going on.
                sources = None
        result = SparesStock(
            0,
            0.0,
            1.0,
            tau,
            fleet,
            on_order,
            at_demand,
            sources=sources,
            exact=exact,
            emergency_time=emergency_time,
            emergency_cost=emergency_cost,
        )
        stock = 0
        while not (
            (
                fill_rate is None
                or result.fill_rate_for(stock) >= fill_rate - 1e-12
            )
            and (
                stockout_probability is None
                or result.stockout_probability_for(stock)
                <= stockout_probability + 1e-12
            )
        ):
            stock += 1
        held = result.fill_rate_for(stock)
        urgent: Dict[str, Any] = {}
        if emergency_time is not None:
            rate_held = result.emergency_rate_for(stock)
            urgent = {
                "emergency_probability": result.emergency_probability_for(
                    stock
                ),
                "emergency_rate": rate_held,
                "emergency_cost_rate": (
                    None
                    if emergency_cost is None
                    else rate_held * emergency_cost
                ),
            }
        return dataclasses.replace(
            result,
            stock=stock,
            fill_rate=held,
            stockout_probability=result.stockout_probability_for(stock),
            **urgent,
        )

    out: Dict[Hashable, SparesStock] = {}
    for node in rbd.components:
        if node in chosen:
            out[node] = stocked((node,))
        elif node in nested:
            from repyability.rbd import _shutdowns

            inner = rbd.components[node]
            _shutdowns.refuse(inner, "spares_stock")
            found = spares_stock(
                inner,
                lead_time,
                fill_rate=fill_rate,
                stockout_probability=stockout_probability,
                nodes=None,
                fleet=fleet,
                parts=None,
                mc_samples=mc_samples,
                seed=seed,
                emergency_time=emergency_time,
                emergency_cost=emergency_cost,
            )
            out.update({(node, key): value for key, value in found.items()})
    for part, members in pools.items():
        out[part] = dataclasses.replace(stocked(members), members=members)
    _simulated_long_run(
        rbd,
        out,
        {node: (node,) for node in chosen},
        pools,
        tau,
        fill_rate,
        stockout_probability,
        fleet,
        mc_samples,
        seed,
    )
    _say_inexact(rbd, out, {**{node: (node,) for node in chosen}, **pools})
    return out


def _dates(model) -> Optional[tuple]:
    """What names the dates a component is replaced or tested on, the same
    in every system of a fleet (None for one on no dates of its own)."""
    if isinstance(model, Block):
        return Block, model.interval
    if isinstance(model, Tested):
        return Tested, model.interval, model.first
    return None


def _on_order(
    models: list, fleet: int, tau: float
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """The chances of 0, 1, 2, ... on order for ``fleet`` units of each of
    ``models`` that share a shelf, at a random time and as a demand finds
    them, were the demand to go on; and whether some of the units are on the
    same dates.

    The units are independent, but for those on the same dates, which are
    taken together (``_on_dates``). So a demand finds what its own unit has on
    order as it asks, and what the others have at a random time; and it is
    each unit's by its share of the long-run rates."""
    if tau <= 0.0:  # an order is in as it is placed
        return np.ones(1), np.ones(1), False
    dated: Dict[tuple, list] = {}
    for model in models:
        dated.setdefault(_dates(model) or (len(dated),), []).append(model)
    parts = []
    for dates, alike in dated.items():
        if len(dates) > 1:
            parts.append((*_on_dates.in_a_lead_time(alike, fleet, tau), 1))
            continue
        (model,) = alike
        if isinstance(model, Chain):
            random = _failures(model, "random", tau)
            arrival = _failures(model, "arrival", tau)
        else:
            random, arrival = _renewals.in_a_lead_time(model, tau)
        parts.append((random, arrival, rate(model), fleet))
    on_order = [_fleet(random, copies) for random, _, _, copies in parts]
    each = [per_time * copies for _, _, per_time, copies in parts]
    at_demand = np.zeros(1)
    for i, (random, arrival, _, copies) in enumerate(parts):
        found = _summed(
            [arrival, _fleet(random, copies - 1)]
            + [law for j, law in enumerate(on_order) if j != i]
        )
        size = max(len(at_demand), len(found))
        at_demand = np.pad(at_demand, (0, size - len(at_demand)))
        at_demand += (
            each[i] / sum(each) * np.pad(found, (0, size - len(found)))
        )
    return (
        _summed(on_order),
        at_demand / at_demand.sum(),
        any(
            len(dates) > 1 and fleet * len(alike) > 1
            for dates, alike in dated.items()
        ),
    )


def _say_inexact(
    rbd,
    out: Dict[Hashable, SparesStock],
    shelves: Dict[Hashable, Tuple[Hashable, ...]],
) -> None:
    """Warn of the stocks that come from runs of the shelf, or from the
    approximation: that with how to get the shelf's own, given as each one's
    ``reason`` too."""
    from repyability.rbd import _shelves

    for name, members in shelves.items():
        if out[name].method == "simulated":
            warnings.warn(str(out[name].reason), stacklevel=outside_level())
        if out[name].method != "approximate":
            continue
        refused = _shelves.why_none(rbd, members)
        reason = (
            f"The stock of {name!r} is an approximation: units waiting for a "
            "spare are taken to slow the demand as units of one constant "
            "failure rate do. Where stock-outs are common, its fill rate and "
            "stock-out probability can be several percent off, either way, "
            "and more for lives that wear out. "
            if out[name].sources
            else f"The stock of {name!r} is an approximation: its units are "
            "replaced on the same dates, and are taken to go on asking for "
            "spares while they wait for one. Where stock-outs are common they "
            "ask for fewer, and more is met from the shelf than this says, by "
            "several percent or more. "
        ) + (
            "spares_stock(method='simulate'), over a horizon of many lead "
            "times, runs the shelf itself."
            if refused is None
            else f"The shelf cannot be simulated for it, as {refused}: use a "
            "higher target, where stock-outs are rare and it is close."
        )
        out[name] = dataclasses.replace(out[name], reason=reason)
        warnings.warn(reason, stacklevel=outside_level())


#: A long-run stock is simulated (``_simulated_long_run``) where each
#: unit's demand in a lead time is at least ``LONG_LEAD`` on average, its
#: lives are not at one constant rate (wear-out lives), and stock-outs
#: are common at the margin: one spare fewer than the approximation's
#: stock leaves the shelf empty ``COMMON_STOCKOUT`` of the time or more.
LONG_LEAD = 1.0
COMMON_STOCKOUT = 0.1
#: The runs of the simulated long run at each stock, by default, and each
#: run's length in the shelf's demands (from new with a full shelf, whose
#: start it outweighs).
LONG_RUN_SAMPLES = 200
LONG_RUN_DEMANDS = 500
#: Its seed, by default: a long-run stock is the same at every call.
LONG_RUN_SEED = 1


def _simulated_long_run(
    rbd,
    out: Dict[Hashable, SparesStock],
    singles: Dict[Hashable, Tuple[Hashable, ...]],
    pools: Dict[Hashable, Tuple[Hashable, ...]],
    tau: float,
    fill_rate,
    stockout_probability,
    fleet: int,
    mc_samples,
    seed,
) -> None:
    """Where the long-run values are an approximation that errs (each
    unit's demand in a lead time ``LONG_LEAD`` or more, lives not at a
    constant rate, and stock-outs common at the margin, ``COMMON_STOCKOUT``:
    wear-out lives with a lead time of a life or more, whose waits put the
    demands in step with the orders' arrivals), find the stock with the
    shelf in the runs instead: ``LONG_RUN_SAMPLES`` runs of
    ``LONG_RUN_DEMANDS``
    demands on average, at stocks 0, 1, ... until the fill rate and the
    time out of stock over them meet the targets. The result says so
    (``method``, ``reason``) and keeps every stock tried
    (``simulated``); one the shelf cannot be simulated for stays the
    approximation."""
    from repyability.rbd import _shelves

    flagged = {}
    for name, members in {**singles, **pools}.items():
        result = out[name]
        if result.exact or not result.sources:
            continue
        if all(_memoryless(_replacements(rbd, m, True)) for m in members):
            continue  # constant rates: the approximation is close
        per_unit = float(
            np.dot(np.arange(len(result.on_order)), result.on_order)
        ) / int(result.sources)
        margin = result.stockout_probability_for(result.stock - 1)
        if per_unit >= LONG_LEAD and margin >= COMMON_STOCKOUT:
            flagged[name] = (members, per_unit)
    for name, (members, per_unit) in flagged.items():
        refused = _shelves.why_none(rbd, members)
        lives = f"{per_unit:.3g}"
        if refused is not None:
            continue
        rate = (
            float(
                np.dot(np.arange(len(out[name].on_order)), out[name].on_order)
            )
            / tau
        )
        found = spares_stock_simulated(
            rbd,
            tau,
            horizon=LONG_RUN_DEMANDS / rate,
            fill_rate=fill_rate,
            stockout_probability=stockout_probability,
            no_stockout=None,
            nodes=None if name in pools else [name],
            fleet=fleet,
            parts={name: list(members)} if name in pools else None,
            repairs=False,
            mc_samples=LONG_RUN_SAMPLES if mc_samples is None else mc_samples,
            seed=LONG_RUN_SEED if seed is None else seed,
            confidence=0.95,
        )[name]
        out[name] = dataclasses.replace(
            out[name],
            stock=found.stock,
            fill_rate=found.fill_rate,
            stockout_probability=found.stockout_probability,
            method="simulated",
            reason=(
                f"The stock of {name!r} is estimated: each unit's demand in "
                f"a lead time is {lives} on average "
                f"(at least {LONG_LEAD:g}), its lives are not at a "
                "constant rate, and stock-outs are "
                "common at the margin: the long-run "
                "approximation would hold more than needed, as the waits "
                "put the demands in step with the orders' arrivals. The "
                f"stock is the shelf's in {found.n_simulations} runs of "
                f"{found.horizon:.6g} (about {LONG_RUN_DEMANDS} demands "
                "each, from new), its fill rate and stock-out probability "
                "to about 0.01: use spares_stock(method='simulate') with a "
                "longer horizon and more mc_samples for closer ones."
            ),
            simulated={
                s: {
                    "fill_rate": v["fill_rate"],
                    "stockout_probability": min(
                        v["stockout_probability"], 1.0
                    ),
                }
                for s, v in found.by_stock.items()
            },
        )


#: The most spares ``spares_stock(method="simulate")`` tries on a shelf.
MAX_SIMULATED_STOCK = 200


def _no_stockout_bound(runs: int, clear: int, confidence: float) -> float:
    """The lower Clopper-Pearson bound, at ``confidence``, on the chance
    of a run with no stock-out, from ``clear`` such runs of ``runs``."""
    from scipy import stats

    if clear == 0:
        return 0.0
    return float(stats.beta.ppf(1.0 - confidence, clear, runs - clear + 1))


def _emergency_values(rows) -> dict:
    """The emergency orders over a shelf's runs, with their standard
    errors (that of the share of the orders, a ratio of two sums over the
    runs, from the runs' differences from it)."""
    runs = len(rows)
    demands = np.array([row.demands for row in rows], dtype=float)
    urgent = np.array([row.emergencies for row in rows], dtype=float)
    share = urgent.sum() / demands.sum() if demands.any() else 0.0
    error = np.std(urgent - share * demands, ddof=1) if runs > 1 else math.nan
    return {
        "emergency_probability": float(share),
        "emergency_probability_se": float(
            error / math.sqrt(runs) / demands.mean() if demands.any() else 0.0
        ),
        "mean_emergencies": float(urgent.mean()),
        "mean_emergencies_se": montecarlo.standard_error(urgent, False),
    }


def _shelf_values(rows, horizon: float, confidence: float) -> dict:
    """A shelf's values over its runs' records (see ``_shelves.Record``)."""
    runs = len(rows)
    demands = sum(row.demands for row in rows)
    waited = sum(row.stockouts for row in rows)
    clear = sum(1 for row in rows if row.stockouts == 0)
    return {
        "no_stockout": clear / runs,
        "no_stockout_bound": _no_stockout_bound(runs, clear, confidence),
        "fill_rate": 1.0 if demands == 0 else 1.0 - waited / demands,
        "stockout_probability": float(
            np.mean([row.out_of_stock for row in rows]) / horizon
        ),
        "mean_wait": float(np.mean([row.waited for row in rows])),
        "mean_demand": demands / runs,
    }


def spares_stock_simulated(
    rbd,
    lead_time: float,
    *,
    horizon,
    fill_rate: Optional[float],
    stockout_probability: Optional[float],
    no_stockout: Optional[float],
    nodes,
    fleet: int,
    parts,
    repairs: bool,
    mc_samples: Optional[int],
    seed,
    confidence: float,
    emergency_time: Optional[float] = None,
    emergency_cost: Optional[float] = None,
) -> Dict[Hashable, Any]:
    """``RepairableRBD.spares_stock(method="simulate")``: each component's
    (and part's) shelf simulated at stocks 0, 1, ... on one seed, until
    each meets its targets over ``horizon`` from new."""
    from repyability.rbd import _event_loop, _npv_runs, _shelves
    from repyability.rbd.results import SimulatedSparesStock
    from repyability.utils import checks

    _targets(fill_rate, stockout_probability, no_stockout)
    if horizon is None:
        raise ValueError(
            "spares_stock(method='simulate') needs a horizon: the window "
            "the shelf must get through, from new."
        )
    end = _horizon(horizon)
    if end == 0.0:
        raise ValueError(
            "horizon must be more than 0: the window the shelf must get "
            "through."
        )
    urgent = _shelves.emergencies(
        emergency_time, emergency_cost, _horizon(lead_time)
    )
    fleet = _whole("fleet", fleet)
    level = checks.number_or_nan(confidence)
    if not 0.0 < level < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}.")
    n = checks.whole_number(
        10_000 if mc_samples is None else mc_samples, "mc_samples"
    )
    montecarlo.check_count(n, False, "mc_samples")
    seed = _npv_runs._seed(seed)
    chosen, pools, counted = _spares_counted(rbd, nodes, parts, True)
    if nodes is None and parts is None:
        # Each sub-system's components too, on shelves of their own in
        # its own loop, as (node, component).
        chosen = counted = _shelves.components(rbd)
    for node in counted:
        _shelves.require(rbd, node, "spares_stock(method='simulate')")
    members: Dict[Hashable, Tuple[Hashable, ...]] = {
        node: (node,) for node in chosen
    }
    members.update(pools)
    run_rbd = rbd
    if fleet > 1:
        # One shelf for the fleet's systems: one diagram of their copies.
        run_rbd = _shelves.fleet_of(rbd, fleet)
        members = {
            name: tuple((j, node) for j in range(fleet) for node in m)
            for name, m in members.items()
        }

    def meets(values: dict) -> bool:
        return (
            (fill_rate is None or values["fill_rate"] >= fill_rate)
            and (
                stockout_probability is None
                or values["stockout_probability"] <= stockout_probability
            )
            and (
                no_stockout is None
                or values["no_stockout_bound"] >= no_stockout
            )
        )

    tried: Dict[Hashable, Dict[int, dict]] = {name: {} for name in members}
    found: Dict[Hashable, int] = {}
    stock = 0
    while len(found) < len(members):
        if stock > MAX_SIMULATED_STOCK:
            short = [name for name in members if name not in found]
            raise ValueError(
                f"No stock up to {MAX_SIMULATED_STOCK} meets the targets "
                f"for {short!r} in {n} runs: a no_stockout target needs "
                "enough runs for its bound to reach it (more mc_samples), "
                "or ask for less."
            )
        left = {name: m for name, m in members.items() if name not in found}
        shelves = _shelves.Shelves(
            {
                name: _shelves.shelf(
                    stock, lead_time, repairs, "the shelf", urgent
                )
                for name in left
            },
            {node: name for name, m in left.items() for node in m},
        )
        tally = _event_loop._run(
            _shelves.shelved(run_rbd, shelves),
            end,
            set(),
            set(),
            "p",
            n,
            False,
            seed,
        )
        assert tally.shelves is not None  # a run with shelves records them
        runs = list(tally.shelves)
        for name in left:
            rows = [run[name] for run in runs]
            values = _shelf_values(rows, end, level)
            if emergency_time is not None:
                values.update(_emergency_values(rows))
            tried[name][stock] = values
            if meets(values):
                found[name] = stock
        stock += 1
    out: Dict[Hashable, Any] = {}
    for name, held in found.items():
        values = tried[name][held]
        out[name] = SimulatedSparesStock(
            stock=held,
            **values,
            lead_time=float(lead_time),
            horizon=end,
            confidence=float(level),
            by_stock={
                s: {"stock": s, **v} for s, v in sorted(tried[name].items())
            },
            n_simulations=n,
            seed=seed,
            members=pools.get(name),
            emergency_time=emergency_time,
            emergency_cost=emergency_cost,
            mean_emergency_cost=(
                None
                if emergency_cost is None
                else emergency_cost * values["mean_emergencies"]
            ),
        )
    return out


def _targets(fill_rate, stockout_probability, no_stockout) -> None:
    """Check the simulated stock's targets: one at least, each a share."""
    given = {
        "fill_rate": fill_rate,
        "stockout_probability": stockout_probability,
        "no_stockout": no_stockout,
    }
    if all(target is None for target in given.values()):
        raise ValueError(
            "Give a no_stockout, a fill_rate or a stockout_probability (or "
            "several)."
        )
    for name, target in given.items():
        if target is not None and not 0.0 < target < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {target!r}.")


def require_exact_stock(horizon, no_stockout, repairs, mc_samples, seed):
    """Refuse what only ``spares_stock(method="simulate")`` takes (the
    long run takes ``mc_samples`` and ``seed`` for a stock it simulates,
    see ``_simulated_long_run``)."""
    given = [
        name
        for name, value, default in (
            ("horizon", horizon, None),
            ("no_stockout", no_stockout, None),
            ("repairs", repairs, False),
        )
        if value is not default
    ]
    if given:
        raise ValueError(
            f"{', '.join(given)} {'is' if len(given) == 1 else 'are'} for "
            "method='simulate' (a horizon from new, the shelf simulated); "
            "the exact stock is the long run's: leave "
            f"{'it' if len(given) == 1 else 'them'} out, or pass "
            "method='simulate'."
        )
