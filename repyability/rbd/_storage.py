"""A tank (a stockpile, a buffer) between two stages of a diagram: the
``storage`` of ``RepairableRBD.delivery`` (UC-173 of the maintenance
README).

Between changes the level moves in a straight line. The second stage takes
the lesser of its capacity and the demand, the first makes all it can, and
the tank takes up the difference, until it is empty (the second then gets
only what the first makes) or full (the first then makes only what is
taken). So ``followed`` takes many simulated histories at once, each from
its next change to the one after it (of a component, of the demand, or the
tank's running empty or full), with nothing approximated between them."""

import math
from typing import Dict, Hashable, List, NamedTuple, Tuple

import networkx as nx
import numpy as np

from repyability.rbd import _curves
from repyability.rbd.demand import DemandSchedule
from repyability.rbd.results import _meeting
from repyability.utils import checks

#: The keys of a storage.
KEYS = ("size", "level", "idle_ageing")


class _Stage:
    """One side of the tank: the diagram up to it, or from it on (its nodes
    ``drawn``, from ``start`` to ``end``), and how much the components there
    can carry between them. A component that both sides need is in both."""

    def __init__(self, rbd, drawn: set, start, end):
        aliases = rbd._component_aliases()
        here = {aliases.get(node, node) for node in drawn}
        self.nodes: List[Hashable] = [n for n in rbd.components if n in here]
        self._side = rbd._shallow_copy()
        self._side.input_node, self._side.output_node = start, end
        self._side._modules = self._side._decompose_graph(
            rbd.G.subgraph(drawn)
        )
        self._known: Dict[bytes, float] = {}

    def carries(self, up: np.ndarray) -> np.ndarray:
        """How much, for each row of ``up``: which of ``nodes`` are up."""
        keys = [row.tobytes() for row in up]
        new = [key for key in dict.fromkeys(keys) if key not in self._known]
        if new:
            works = np.frombuffer(b"".join(new), dtype=bool)
            levels, chances = self._side._capacity_in_states(
                dict(zip(self.nodes, works.reshape(len(new), -1).T)), len(new)
            )
            # (With every component up or down, one level is certain.)
            self._known.update(zip(new, levels[chances.argmax(axis=0)]))
        return np.array([self._known[key] for key in keys])


class Tank(NamedTuple):
    """A ``storage`` as given, checked: the junction it stands at, what it
    holds and what is in it at 0, whether a stage that stands waiting (or
    runs slowed) ages all the same, and the two stages."""

    node: Hashable
    size: float
    level: float
    idle_ageing: bool
    stages: Tuple[_Stage, _Stage]


def tank_of(rbd, storage) -> Tank:
    """The ``storage`` of ``delivery``, checked against the diagram."""
    if not isinstance(storage, dict) or not storage:
        raise ValueError(
            "storage must be a dict of the junction a tank stands at and "
            "what it holds, {node: {'size': ..., 'level': ...}}; got "
            f"{storage!r}."
        )
    if len(storage) > 1:
        raise NotImplementedError(
            f"One storage is followed at a time, and {len(storage)} are "
            f"given, {sorted(storage, key=str)}. Give one: a junction with "
            "none passes on what reaches it, as a tank of size 0 does."
        )
    ((node, given),) = storage.items()
    size, level, idle_ageing = _checked(node, given)
    stages = _stages(rbd, node)
    _require_one_level(rbd)
    _require_no_system_outage(rbd)
    if not idle_ageing:
        _require_own_histories(rbd)
        _require_finite(stages)
    return Tank(node, size, level, idle_ageing, stages)


def _checked(node, given) -> Tuple[float, float, bool]:
    """A storage's size, its level at 0 and ``idle_ageing``."""
    if not isinstance(given, dict):
        raise ValueError(
            f"storage {node!r} must be given as a dict, {{'size': ..., "
            f"'level': ...}}; got {given!r}."
        )
    unknown = set(given) - set(KEYS)
    if unknown:
        raise ValueError(
            f"storage {node!r} has unknown key(s) "
            f"{sorted(map(str, unknown))}: it takes {', '.join(KEYS)}."
        )
    size = checks.number_or_nan(given.get("size"))
    if not (math.isfinite(size) and size >= 0.0):
        raise ValueError(
            f"storage {node!r}: size must be a finite number of at least 0, "
            "how much it holds when full (in the capacities' unit times the "
            f"models' unit of time); got {given.get('size')!r}."
        )
    level = checks.number_or_nan(given.get("level", size))
    if not 0.0 <= level <= size:
        raise ValueError(
            f"storage {node!r}: level must be what it holds at 0, a number "
            f"from 0 to its size, {size!r}; got {given['level']!r}."
        )
    idle_ageing = given.get("idle_ageing", True)
    if not isinstance(idle_ageing, bool):
        raise ValueError(
            f"storage {node!r}: idle_ageing must be True or False, whether "
            "a stage's components age while it stands waiting; got "
            f"{idle_ageing!r}."
        )
    return size, level, idle_ageing


def _stages(rbd, node) -> Tuple[_Stage, _Stage]:
    """What is before the storage and what is after it, if everything that
    flows must pass it."""
    if node not in rbd._junctions():
        raise ValueError(
            f"storage {node!r} must be a junction of the diagram (a node "
            "given PerfectReliability) between the two stages: a component "
            "of its own that can fail goes beside it, before or after."
        )
    if node in rbd.capacity:
        raise ValueError(
            f"storage {node!r} has a capacity in the diagram. What limits "
            "the flow in or out of it goes on a junction of its own, before "
            "or after the storage."
        )
    before, after = nx.ancestors(rbd.G, node), nx.descendants(rbd.G, node)
    beside = set(rbd.G) - before - after - {node}
    round_it = [(a, b) for a, b in rbd.G.edges if a in before and b in after]
    if beside or round_it:
        way = sorted(beside, key=str) or list(round_it[0])
        raise ValueError(
            f"storage {node!r} must take all that flows from the first "
            f"stage to the second, and there is a way round it, by {way}."
        )
    return (
        _Stage(rbd, before | {node}, rbd.input_node, node),
        _Stage(rbd, after | {node}, node, rbd.output_node),
    )


def _require_one_level(rbd) -> None:
    """Raise if a component's capacity is several levels, each for a share
    of the time."""
    several = [n for n, c in rbd.capacity.items() if isinstance(c, dict)]
    if several:
        raise NotImplementedError(
            f"Node(s) {sorted(several, key=str)} have several capacities, "
            "each for a share of the time: a storage's level depends on how "
            "long each one lasts, which those shares do not say. Give each "
            "node one capacity."
        )


def _require_no_system_outage(rbd) -> None:
    """Raise if maintenance waits for an outage of the system, which with
    a storage is not the outage of a stage."""
    waiting = [g for g, spec in rbd._maintenance.items() if spec.system_down]
    if waiting:
        raise NotImplementedError(
            f"Maintenance group(s) {sorted(waiting, key=str)} do their tasks "
            "in an outage of the system (system_down), which the diagram has "
            "whenever either stage is down, though a storage may then keep "
            "the system supplied. Leave out system_down, or the storage."
        )


def _require_own_histories(rbd) -> None:
    """Raise if a component's history is more than its own lives and
    repairs, which waiting (``idle_ageing`` False) then puts off."""
    more = [n for n in rbd.components if not _curves._plain_unit(rbd, n)]
    ties = [
        name
        for name, given in (
            ("repair crews", rbd._crews_couple()),
            ("common-cause groups", rbd.ccf_groups),
            ("dependencies", rbd.dependencies),
            ("shutdowns", rbd._shutdowns),
            ("upgrades", rbd._upgrades),
        )
        if given
    ]
    if more or ties:
        what = [f"node(s) {sorted(more, key=str)}"] * bool(more) + ties
        raise NotImplementedError(
            "With 'idle_ageing' False a component's failures wait while its "
            "stage does, which is followed for components of a life and a "
            "repair alone, each on its own: not with "
            f"{' and '.join(what)}. Leave 'idle_ageing' out, for components "
            "that age whether or not their stage has anything to do."
        )


def _require_finite(stages) -> None:
    """Raise if a stage can carry an unlimited amount: it has no share of
    its capacity to age by."""
    for stage in stages:
        every = np.ones((1, len(stage.nodes)), dtype=bool)
        if stage.nodes and np.isinf(stage.carries(every)[0]):
            raise NotImplementedError(
                "With 'idle_ageing' False a stage ages by the share of its "
                f"capacity that is used, and the one of {stage.nodes} can "
                "carry an unlimited amount: give its nodes a capacity."
            )


def followed(
    tank: Tank, runs, asked: DemandSchedule, times: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """The histories ``runs`` with the tank between their stages. For each
    of them (a column): what ``_delivery._measured`` comes to over the
    window, then the level added up over it, and how long the tank is empty
    and how long full; and the level at each of ``times``, which start at 0
    and end with the window."""
    t, n = runs.time_simulated_to, runs.n_simulations
    before, after = tank.stages
    nodes = before.nodes + after.nodes
    first = np.arange(len(nodes)) < len(before.nodes)
    changes, place = _laid_out([runs.components[c]._data for c in nodes], n)
    up = np.array(
        [runs.components[c]._data.start for c in nodes], dtype=bool
    ).T
    makes, takes = before.carries(up[:, first]), after.carries(up[:, ~first])

    # Where the demand changes, or the level is asked for. (A history that
    # has reached the last, the window's end, stays there: the time to the
    # next is 0.)
    starts, _, demands = asked.steps(t)
    cuts = np.union1d(starts, times)
    last = cuts.size - 1
    wanted = demands[np.searchsorted(starts, cuts, side="right") - 1]
    row = np.where(np.isin(cuts, times), np.searchsorted(times, cuts), -1)
    cuts = np.append(cuts, t)

    now, piece = np.zeros(n), np.zeros(n, dtype=int)
    level = np.full(n, tank.level)
    levels = np.full((times.size, n), tank.level)
    # How far each component is in its own history, which runs slower than
    # the clock while its stage waits, if it does not age then.
    reached = np.zeros(up.shape)
    # The tank is at an end while it holds what it does there, but for the
    # rounding of all that went in and out (as ``_meeting`` has a demand).
    rounding = 1e-9 * tank.size
    totals = np.zeros((7, n))
    while np.any(piece < last):
        demand = wanted[piece]
        met = _meeting(takes, demand)
        out = np.where(met, demand, takes)
        gain = makes - out
        gain[(gain < 0.0) & _meeting(makes, out)] = 0.0
        dry = (gain < 0.0) & (level <= 0.0)
        brim = (gain > 0.0) & (level >= tank.size)
        got = np.where(dry, makes, out)
        rate = np.where(dry | brim, 0.0, gain)

        pace = np.ones(up.shape)
        if not tank.idle_ageing:
            for side, flow, able in (
                (first, np.where(brim, out, makes), makes),
                (~first, got, takes),
            ):
                used = np.divide(flow, able, np.zeros(n), where=able > 0.0)
                pace[:, side] = np.where(up[:, side], used[:, None], 1.0)

        # The next change: of the level's rate, of a component, of the
        # demand (or a time the level is asked for).
        room = np.where(rate > 0.0, tank.size - level, level)
        edge = np.divide(
            room, np.abs(rate), np.full(n, np.inf), where=rate != 0.0
        )
        # (A unit dead on arrival is so whether or not its stage waits.)
        when = changes[place]
        never = np.where(when > reached, np.inf, 0.0)
        due = np.divide(when - reached, pace, never, where=pace > 0.0)
        cut = cuts[piece + 1] - now
        lasts = np.minimum(np.minimum(edge, due.min(axis=1)), cut)

        with np.errstate(invalid="ignore"):  # (An unlimited rate, no time.)
            moved = level + rate * lasts
        then = np.where(
            lasts == edge, np.where(rate > 0.0, tank.size, 0.0), moved
        )
        supplied = met & ~dry
        totals += lasts * np.array(
            [
                got,
                demand - got,
                supplied,
                ~supplied,
                0.5 * (level + then),
                (rate == 0.0) & (level <= rounding),
                (rate == 0.0) & (level >= tank.size - rounding),
            ]
        )
        level = then

        came = due == lasts[:, None]
        reached = np.where(
            came, when, np.minimum(reached + pace * lasts[:, None], when)
        )
        up ^= came
        place += came
        for side, stage, able in (
            (first, before, makes),
            (~first, after, takes),
        ):
            new = came[:, side].any(axis=1)
            if new.any():
                able[new] = stage.carries(up[np.ix_(new, side)])

        on = (piece < last) & (cut == lasts)
        now = np.where(on, cuts[piece + 1], now + lasts)
        piece += on
        asked_for = np.flatnonzero(on & (row[piece] >= 0))
        levels[row[piece[asked_for]], asked_for] = level[asked_for]
    return totals, levels


def _laid_out(histories: list, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """The changes of several components' histories one after another, each
    simulation's followed by one that never comes; and where each
    simulation's first change is (a row), for each component (a column)."""
    changes, place, at = [], [], 0
    for history in histories:
        whose = history.positions[0]
        times = np.full(history.times.size + n, np.inf)
        times[np.arange(history.times.size) + whose] = history.times
        changes.append(times)
        place.append(at + history.offsets[:-1] + np.arange(n))
        at += times.size
    return np.concatenate(changes), np.column_stack(place)
