"""A ``RepairableRBD``'s importance measures: Birnbaum's and the measures
built on it (improvement potential, risk achievement and reduction
worth, criticality, Fussell-Vesely), in the long run or at a time, and
the measures of change (``differential_importance``, ``joint_importance``,
``availability_rate``, ``barlow_proschan_importance``), with repair crews'
and common-cause groups' chains where they couple the components. The
methods of ``RepairableRBD`` of those names call these.
"""

import functools
import itertools
import math
import warnings
from collections import Counter
from collections.abc import Mapping
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np
from surpyval import Exponential

from repyability.rbd import (
    _ccf_groups,
    _chain_transient,
    _crews,
    _curves,
    _importance_time,
    _in_step,
    _long_run,
    _measures,
    _near_a_guarantee,
    _rates,
    _sensitivity,
    _windows,
)
from repyability.rbd._common import (
    _constant_rate,
    _squeeze_values,
)
from repyability.rbd.rbd import Pairs
from repyability.rbd.results import (
    PFDBreakdown,
    RateBreakdown,
)
from repyability.utils.checks import (
    nonnegative_times,
    one_of,
)
from repyability.utils.wrappers import outside_level

#: The most that may jump at one instant with a hidden common-cause group's
#: tests among them, no two of them alike: the Shapley value takes every
#: subset (and where some are alike, how many of each, no more in all).
_MAX_PLAYERS = 12


def _importance_probabilities(
    rbd, working_nodes, broken_nodes
) -> Tuple[dict, dict, np.ndarray, Optional[np.ndarray]]:
    """``_long_run_points`` for the importance measures: with limited
    repair crews the states of the crews' Markov chain, in each of
    which every node the crews work on is up or down for certain
    (#146). (With common-cause groups, see ``_ccf_long_run_measure``.)"""
    return _long_run._long_run_points(rbd, working_nodes, broken_nodes)


def _importance_over_time(
    rbd,
    spec: "_importance_time.Spec",
    working_nodes,
    broken_nodes,
    x,
    window,
    state,
) -> dict:
    """An importance measure at the times ``x`` or over the window
    ``[0, window)`` (#191, see ``_importance_time``), from new or from
    the components' ``state``."""
    if x is None and window is None:
        raise ValueError(
            "state is where the components start from, for a measure at "
            "times (x) or over a window (window): give one of them. The "
            "long-run measure does not depend on it."
        )
    if spec.name == _importance_time.FUSSELL_VESELY:
        if spec.fv_type not in ("c", "p"):
            raise ValueError(
                "fv_type must be either 'c' (cut-set) or 'p' (path-set), "
                f"fv_type={spec.fv_type!r} was given."
            )
        one_of("method", spec.method, ("exact", "rare_event"))
    if spec.name == _importance_time.CRITICALITY and spec.kind not in (
        "failure",
        "success",
    ):
        raise ValueError(
            f"kind must be 'failure' or 'success', got {spec.kind!r}."
        )
    return _importance_time.measure(
        rbd,
        spec,
        working_nodes,
        broken_nodes,
        x=x,
        window=window,
        state=state,
    )


def _crew_held_importance(
    rbd, measure: str, working_nodes, broken_nodes
) -> dict:
    """With limited repair crews, a long-run importance measure of each
    node from the system's unavailability with it held working and failed
    (see ``_importance_time.held``)."""
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    return _squeeze_values(
        _importance_time.held(
            rbd,
            measure,
            working,
            broken,
            lambda up, down: np.float64(rbd.mean_unavailability(up, down)),
        )
    )


def _failure_importance(
    rbd,
    measure,
    name,
    of_probabilities,
    working,
    broken,
    x,
    window,
    state,
) -> dict[Any, Any]:
    """A measure of the nodes' importance to the system's failure
    (Birnbaum, improvement potential, RAW, RRW): over time where ``x``,
    ``window`` or ``state`` is given, through the common-cause groups'
    or the coupled crews' chains where there are any, and otherwise
    from the nodes' long-run availabilities (``of_probabilities``, the
    structure's measure of them)."""
    if x is not None or window is not None or state is not None:
        return _importance_over_time(
            rbd,
            _importance_time.Spec(measure, "failure"),
            working,
            broken,
            x,
            window,
            state,
        )
    if rbd._crews_couple():
        return _crew_held_importance(rbd, name, working, broken)
    if rbd._joint_groups:
        return _ccf_groups._ccf_long_run_measure(rbd, name, working, broken)
    node_probabilities, node_failures, weights, _ = _importance_probabilities(
        rbd, working, broken
    )
    return _squeeze_values(
        of_probabilities(node_probabilities, weights, node_failures)
    )


def birnbaum_importance(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
) -> dict[Any, Any]:
    """See ``RepairableRBD.birnbaum_importance``."""
    return _failure_importance(
        rbd,
        _importance_time.BIRNBAUM,
        "birnbaum",
        rbd._birnbaum_importance,
        working_nodes,
        broken_nodes,
        x,
        window,
        state,
    )


def improvement_potential(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
) -> dict[Any, Any]:
    """See ``RepairableRBD.improvement_potential``."""
    return _failure_importance(
        rbd,
        _importance_time.IMPROVEMENT,
        "improvement",
        rbd._improvement_potential,
        working_nodes,
        broken_nodes,
        x,
        window,
        state,
    )


def risk_achievement_worth(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
) -> dict[Any, Any]:
    """See ``RepairableRBD.risk_achievement_worth``."""
    return _failure_importance(
        rbd,
        _importance_time.RAW,
        "raw",
        rbd._risk_achievement_worth,
        working_nodes,
        broken_nodes,
        x,
        window,
        state,
    )


def risk_reduction_worth(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
) -> dict[Any, Any]:
    """See ``RepairableRBD.risk_reduction_worth``."""
    return _failure_importance(
        rbd,
        _importance_time.RRW,
        "rrw",
        rbd._risk_reduction_worth,
        working_nodes,
        broken_nodes,
        x,
        window,
        state,
    )


def criticality_importance(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    kind: str,
    *,
    x,
    window,
    state,
) -> dict[Any, Any]:
    """See ``RepairableRBD.criticality_importance``."""
    if x is not None or window is not None or state is not None:
        return _importance_over_time(
            rbd,
            _importance_time.Spec(_importance_time.CRITICALITY, kind),
            working_nodes,
            broken_nodes,
            x,
            window,
            state,
        )
    if _ccf_groups._own_chains(rbd):
        return _ccf_groups._ccf_long_run_measure(
            rbd, "criticality", working_nodes, broken_nodes, kind=kind
        )
    node_probabilities, node_failures, weights, _ = _importance_probabilities(
        rbd, working_nodes, broken_nodes
    )
    return _squeeze_values(
        rbd._criticality_importance(
            node_probabilities,
            kind,
            weights=weights,
            node_failures=node_failures,
        )
    )


def fussell_vesely(
    rbd,
    fv_type: str,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    *,
    x,
    window,
    state,
) -> dict[Any, Any]:
    """See ``RepairableRBD.fussell_vesely``."""
    if x is not None or window is not None or state is not None:
        return _importance_over_time(
            rbd,
            _importance_time.Spec(
                _importance_time.FUSSELL_VESELY,
                "failure",
                fv_type=fv_type,
                method=method,
            ),
            working_nodes,
            broken_nodes,
            x,
            window,
            state,
        )
    if _ccf_groups._own_chains(rbd):
        return _ccf_groups._ccf_long_run_measure(
            rbd,
            "fussell_vesely",
            working_nodes,
            broken_nodes,
            fv_type=fv_type,
            method=method,
        )
    node_probabilities, node_failures, weights, _ = _importance_probabilities(
        rbd, working_nodes, broken_nodes
    )
    return _squeeze_values(
        rbd._fussell_vesely(
            node_probabilities,
            fv_type,
            method,
            weights=weights,
            node_failures=node_failures,
        )
    )


def differential_importance(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
    over: str,
    change: str,
    kind: str,
    improving: bool,
    groups: Optional[Mapping[Hashable, Collection[Hashable]]],
    rel_step: Optional[float],
) -> dict:
    """See ``RepairableRBD.differential_importance``."""
    from ._differential import (
        check,
        flattened,
        proportional_scales,
        shares,
    )

    check(over, change, kind)
    held = set(working_nodes or ()) | set(broken_nodes or ())
    timed = {
        key: value
        for key, value in (("x", x), ("window", window), ("state", state))
        if value is not None
    }
    if over == "components":
        if change == "uniform":
            values = rbd.birnbaum_importance(
                working_nodes, broken_nodes, **timed
            )
        else:
            values = rbd.criticality_importance(
                working_nodes, broken_nodes, kind, **timed
            )
        contributions = {
            node: (0.0 * np.asarray(v) if node in held else v)
            for node, v in values.items()
        }
    else:
        derivatives = flattened(
            rbd.parameter_sensitivity(
                working_nodes,
                broken_nodes,
                x=x,
                window=window,
                state=state,
                rel_step=rel_step,
            )
        )
        levers = [
            lever for lever in _sensitivity._levers(rbd) if not lever.discrete
        ]
        continuous = {(lever.key, lever.name) for lever in levers}
        kept = [key for key in derivatives if key in continuous]
        scale = (
            proportional_scales(levers, kept)
            if change == "proportional"
            else dict.fromkeys(kept, 1.0)
        )
        contributions = {
            key: np.asarray(derivatives[key], dtype=float) * scale[key]
            for key in kept
        }
    scalar = np.ndim(x) == 0 and np.ndim(window) == 0
    return shares(contributions, groups, scalar, improving)


def _independent_rates(
    rbd, flat, horizon: float, scale: float, working, broken, states, checked
) -> Tuple[dict, np.ndarray, dict]:
    """``availability_rate``'s parts with independent components: each
    component's Birnbaum importance times its own rate (as ``checked`` gives
    them), the times the components jump, and each one's part in each jump
    (see ``_rates``)."""
    # A little past the last time, for the differences there.
    curves = _curves._availability_curves(
        rbd, 1.01 * scale, working | broken, state=states
    )

    def importances(values: dict) -> dict:
        size = len(next(iter(values.values()))) if values else len(flat)
        return rbd._importances(
            _windows._filled(rbd, values, size, working, broken)
        )[0]

    def rates(x: np.ndarray) -> dict:
        importance = importances(
            {node: curve.at(x) for node, curve in curves.items()}
        )
        return {
            node: importance[node] * _rates.derivative(curves[node], x, scale)
            for node in curves
        }

    parts = checked(rates)
    if np.any(flat == 0.0):

        def at_down(down: dict) -> dict:
            size = len(next(iter(down.values())))
            return rbd._importances(
                *_windows._filled_pair(rbd, down, size, working, broken)
            )[0]

        for node, start in _rates.just_after_0(curves, at_down, scale).items():
            parts[node] = np.where(flat == 0.0, start, parts[node])
    jump_times, before, after = _rates.jumps(curves, horizon)
    return (
        parts,
        jump_times,
        _rates.split_jumps(importances, before, after),
    )


def _crew_rates(
    rbd, flat, horizon: float, scale: float, working, broken, states, checked
) -> Tuple[dict, np.ndarray, dict]:
    """``availability_rate``'s parts with limited repair crews (#199).
    The system is up with probability ``sum_m p(t) u_m w_m(t)`` (see
    ``_chain_transient.CrewCurve``), so its rate is ``sum_m p(t) Q u_m
    w_m(t)`` plus ``sum_m p(t) u_m w_m'(t)``. Split by the component
    whose failures and repairs make each transition, ``Q = sum_i Q_i``
    (``_crew_chain.CrewChain.changes``), the first is the chain's
    components' parts, each ``p(t) Q_i u_m`` one more vector of the
    crews' uniformized chain, exact; the second, the nested RBDs', each
    one's Birnbaum importance over the chain times its own rate, as for
    independent components, and their jumps are split likewise."""
    nested = _curves._require_crew_over_time(rbd, frozenset(working | broken))
    chain = _crews._crew_chain(rbd, working, broken, states)
    # (A column for each component, then one for each common-cause
    # group's shared causes: see _crew_chain.CrewChain.changes.)
    keys = _curves._cause_keys(rbd, chain)
    size, count = len(chain.probabilities), len(keys)
    patterns = 2 ** len(nested)
    ups = [
        _curves._crew_vectors(
            rbd,
            chain,
            {
                node: np.full(size, float((m >> j) & 1))
                for j, node in enumerate(nested)
            },
            working,
            broken,
            "p",
        )[0]
        for m in range(patterns)
    ]
    uniformized = _curves._crew_followed(
        chain,
        _curves._crew_start(rbd, chain, states),
        ups + [chain.counted(chain.changes(up)) for up in ups],
    )
    curves = {
        node: _curves._beside_crews(
            rbd, node, 1.01 * scale, start=states.get(node)
        )
        for node in nested
    }

    def importances(values: dict, times: np.ndarray) -> dict:
        columns = uniformized.values(times)[:, :patterns]
        return dict(
            zip(
                nested,
                _chain_transient.pattern_importances(
                    columns, [values[node] for node in nested]
                ),
            )
        )

    def rates(x: np.ndarray) -> dict:
        columns = uniformized.values(x)
        available = {
            node: np.asarray(curve.at(x), dtype=float)
            for node, curve in curves.items()
        }
        weights = _chain_transient.pattern_weights(
            [available[node] for node in nested]
        )
        parts: Dict[Hashable, np.ndarray] = {}
        for k, node in enumerate(keys):
            own = columns[:, patterns + k + count * np.arange(patterns)]
            parts[node] = np.sum(own * weights, axis=1)
        importance = importances(available, x)
        for node in nested:
            parts[node] = importance[node] * _rates.derivative(
                curves[node], x, scale
            )
        return parts

    parts = checked(rates)
    jump_times, before, after = _rates.jumps(curves, horizon)

    def along(values: dict) -> dict:
        # Each jump's time, for each point of the path between the
        # values either side of it.
        points = len(next(iter(values.values()))) // len(jump_times)
        return importances(values, np.repeat(jump_times, points))

    return parts, jump_times, _rates.split_jumps(along, before, after)


def _groups_rates(
    rbd, flat, horizon: float, scale: float, working, broken, states, checked
) -> Tuple[dict, np.ndarray, dict]:
    """``availability_rate``'s parts with common-cause groups (#199).
    The nodes outside the groups are independent of the groups and of
    each other, so each one's part is its Birnbaum importance (over the
    groups' joint states, see ``_ccf_chain.GroupsSystem``) times its own
    rate. A group's members' states move by its chain, ``p_g'(t) =
    p_g(t) Q_g``, so its part is ``p_g(t) Q_g a_g(t)``, ``a_g(t)`` the
    system's availability with the group in each of its states then.
    Split by whose each move is, ``Q_g`` gives each member the part of its
    own cause and its repairs, and the group, under the tuple of its
    members, that of its causes that strike more than one: from the states
    of the chain where it gives its moves (``_ccf_chain.Moves``), and else
    from the rates of the causes, and of the repairs, which put up a member
    that is down. The jumps are split by ``_groups_jumps``."""
    _ccf_groups._require_free_groups(rbd, working, broken)
    _ccf_groups._require_groups_over_time(rbd, states)
    curve = _ccf_groups._groups_curve(
        rbd, 1.01 * scale, working, broken, "p", states
    )
    curves, system = curve.curves, curve.system
    repairs = [_ccf_groups._repair_rates(rbd, g) for g in rbd._joint_groups]

    def rates(x: np.ndarray) -> dict:
        x = _windows.at_instants([curve], x)
        values = {
            node: np.asarray(c.at(x), dtype=float)
            for node, c in curves.items()
        }
        importance = system.importance(values, x)
        parts: Dict[Any, np.ndarray] = {
            node: importance[node] * _rates.derivative(c, x, scale)
            for node, c in curves.items()
        }
        evaluation = system.at(values, x)
        now = evaluation.system()
        for number, group in enumerate(system.groups):
            if group.moves is None:
                causes = system.causes[number]
                for key, rise in evaluation.caused(number, *causes).items():
                    parts[key] = -rise
                for member, repair in repairs[number].items():
                    up = evaluation.system(hold={member: True})
                    parts[member] -= repair * _measures.gained(now, up)
                if group.period is None:
                    continue
                tables = [each.states(x) for each in system.groups]
                for members, pace, before in group.returning(x):
                    tables[number] = before
                    going = system.at(values, x, tables)
                    down = going.system()
                    for member in members:
                        up = going.system(hold={member: True})
                        rise = pace * _measures.gained(down, up)
                        parts[member] = parts[member] - rise
                continue
            made = evaluation.moved(number, group.down, group.moves, x)
            parts.update({key: -sum(by) for key, by in made.items()})
        return parts

    jump_times, split = _groups_jumps(rbd, curves, system, horizon)
    return checked(rates), jump_times, split


def _groups_jumps(
    rbd, curves: dict, system, horizon: float
) -> Tuple[np.ndarray, dict]:
    """The times in ``(0, horizon]`` at which the system with
    common-cause groups jumps (a scheduled event of a node outside the
    groups, a hidden group's tests), and each one's part in each jump.
    Where only nodes outside the groups jump, independent and the
    system multilinear in them, ``_rates.split_jumps`` splits it. Where
    a test is among what jumps, the members' states are no longer
    independent, and the jump is split by the Shapley value of what
    jumps then (the nodes, and each test, under its member's name),
    the system worked out exactly with each subset of them done: for
    independent nodes alone, the same split."""
    out_times, before, after = _rates.jumps(curves, horizon)
    near = _rates.hair(horizon)
    tests = [group.tests(horizon) for group in system.groups]
    tested = np.array(sorted({t for by in tests for t in by}))
    # A node's jump a rounding from a test is at it.
    alone = np.array(
        [np.all(abs(tested - t) >= _rates.APART * near) for t in out_times],
        bool,
    )
    times = np.unique(np.concatenate([out_times[alone], tested]))
    split: Dict[Any, np.ndarray] = {}

    def part(key) -> np.ndarray:
        if key not in split:
            split[key] = np.zeros(len(times))
        return split[key]

    if alone.any():
        at = out_times[alone]

        def importances(values: dict) -> dict:
            points = len(next(iter(values.values()))) // len(at)
            return system.importance(values, np.repeat(at, points))

        shares = _rates.split_jumps(
            importances,
            {node: v[alone] for node, v in before.items()},
            {node: v[alone] for node, v in after.items()},
        )
        rows = np.searchsorted(times, at)
        for node, values in shares.items():
            part(node)[rows] += values
    sides = {
        node: _rates.either_side(c, tested, near) for node, c in curves.items()
    }
    for k, time in enumerate(tested.tolist()):
        row = int(np.searchsorted(times, time))
        low = {node: float(side[0][k]) for node, side in sides.items()}
        high = {node: float(side[1][k]) for node, side in sides.items()}
        players: List[Tuple[Any, Any]] = [
            (node, None) for node, side in sides.items() if side[2][k]
        ]
        for number, by in enumerate(tests):
            for test in by.get(time, []):
                players.append((number, test))
        for (who, test), value in zip(
            players, _shapley(system, players, low, high, time)
        ):
            key = (
                who
                if test is None
                else system.groups[who].members[test.member]
            )
            part(key)[row] += value
    return times, split


class _Alike(NamedTuple):
    """What jumps at one instant and is alike: a node (``of``), which has no
    ``tests``, or the tests of some alike members of a group (its number), each
    with its place among the players (see ``_shapley``)."""

    of: Any
    tests: List[Any]
    places: List[int]


def _alike(system, players: list) -> List[_Alike]:
    """The ``players``, the tests of a group's alike members together (but for
    a member with two events at the time)."""
    found: Dict[tuple, _Alike] = {}
    events = Counter(
        (who, test.member) for who, test in players if test is not None
    )
    for place, (who, test) in enumerate(players):
        key: tuple = (place,)
        if test is not None and events[who, test.member] == 1:
            kinds = system.groups[who].kinds
            kind = next(those for those in kinds if test.member in those)
            key = (who, kind, test.kind, test.full)
        one = found.setdefault(key, _Alike(who, [], []))
        one.places.append(place)
        if test is not None:
            one.tests.append(test)
    return list(found.values())


def _shapley(
    system, players: list, low: dict, high: dict, time: float
) -> np.ndarray:
    """Each player's Shapley value in the system's jump at ``time`` (see
    ``_groups_jumps``): what its own event adds to the system's availability,
    on average over every order in which they may come, a node at its value
    after the jump (``high``) rather than before (``low``), and a test applied
    to its group's states just before the time. Of the tests of alike members
    only how many are done matters: any so many of them are as likely."""
    alike, count = _alike(system, players), len(players)
    sizes = [len(one.places) for one in alike]
    if math.prod(size + 1 for size in sizes) > 2**_MAX_PLAYERS:
        raise NotImplementedError(
            f"{count} nodes and tests change at time {time:g}, with a "
            "common-cause group's tests among them: their jump is split "
            f"for at most {_MAX_PLAYERS} that are not alike, as yet. Simulate "
            "it with availability()."
        )
    just = float(np.nextafter(time, -np.inf))

    @functools.cache
    def after(number: int, done: Tuple[int, ...], own: Optional[tuple]):
        """A group's members' joint states once so many tests of each kind are
        ``done``. With ``own`` (a kind, whether its own test is done too, and
        whether it is up), given that of a member not among those, and the
        chance of it."""
        group, sets, given = system.groups[number], [], None
        for k, (one, some) in enumerate(zip(alike, done)):
            if one.tests and one.of == number:
                tests = one.tests
                if own is not None and own[0] == k:
                    given = tests[0].member, own[2]
                    sets.append(tests[: int(own[1])])
                    tests = tests[1:]
                sets.append(tests[:some])
        if not sets:
            return group.states(np.array([time])), 1.0
        return group.partly_tested(just, sets, given)

    def evaluated(rows: np.ndarray, own: Optional[tuple] = None):
        """The system with so many of each kind done (``rows``), and the
        chance of what ``own`` gives (see ``after``)."""
        values = {node: np.full(len(rows), v) for node, v in high.items()}
        for one, some in zip(alike, rows.T):
            if not one.tests:
                sides = high[one.of], low[one.of]
                values[one.of] = np.where(some > 0, *sides)
        chance, tables = np.ones(len(rows)), []
        for number in range(len(system.groups)):
            mine = [bool(one.tests) and one.of == number for one in alike]
            its = own if own is not None and mine[own[0]] else None
            found = [
                after(number, tuple(row), its)
                for row in np.where(mine, rows, 0).tolist()
            ]
            states = [each.probabilities for each, _ in found]
            table = found[0][0]
            tables.append(table._replace(probabilities=np.concatenate(states)))
            chance = chance * [share for _, share in found]
        return system.at(values, np.zeros(len(rows)), tables), chance

    def some_of(sizes) -> np.ndarray:
        ways = itertools.product(*(range(size + 1) for size in sizes))
        return np.array(list(ways), dtype=np.int64)

    out = np.zeros(count)
    down = evaluated(some_of(sizes))[0].system()[1]
    down = down.reshape([size + 1 for size in sizes])
    for k, one in enumerate(alike):
        others = [size - (i == k) for i, size in enumerate(sizes)]
        rows = some_of(others)
        # How likely it is that just so many of the others come before it.
        weight = np.array(
            [
                math.prod(map(math.comb, others, row))
                / (count * math.comb(count - 1, sum(row)))
                for row in rows.tolist()
            ]
        )
        if len(one.places) == 1:
            rise = np.take(down, 0, axis=k) - np.take(down, 1, axis=k)
            out[one.places] = weight @ rise.ravel()
            continue
        for done, up in itertools.product((True, False), repeat=2):
            given, chance = evaluated(rows, (k, done, up))
            weights = (1 if done else -1) * weight * chance
            for place, test in zip(one.places, one.tests):
                member = system.groups[one.of].members[test.member]
                out[place] += weights @ given.given([member])[(up,)][1]
    return out


def availability_rate(
    rbd,
    x,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    state,
) -> RateBreakdown:
    """See ``RepairableRBD.availability_rate``."""
    times = nonnegative_times(x)
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    forced = working | broken
    states = _curves._states(rbd, state, forced)
    flat = times.ravel()
    horizon = float(flat.max()) if flat.size else 0.0
    scale = horizon if horizon > 0.0 else 1.0

    def least() -> np.ndarray:
        # What a slope is measured against at the least: a hundredth of what
        # it is of, for a change in proportion to the time.
        up = _windows._system_at(rbd, horizon, working, broken, "p", states)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            return 0.01 * up(flat) / flat

    def rates_at(rates: Callable) -> dict:
        """The parts of the rate that ``rates`` gives, at the times asked
        for, or just after each (see ``_rates.settled``)."""
        # (What is without end times a chance of none is told there.)
        with np.errstate(invalid="ignore"):
            parts = _near_a_guarantee.checked(
                lambda: rates(flat),
                flat,
                "rate of change of the availability",
                least,
            )
        return _rates.settled(parts, rates, flat)

    rates_of = (
        _crew_rates
        if rbd._crews_couple()
        else _groups_rates if rbd._joint_groups else _independent_rates
    )
    parts, jump_times, split = rates_of(
        rbd,
        flat,
        horizon,
        scale,
        working,
        broken,
        states,
        rates_at,
    )
    lost = [key for key, part in parts.items() if not np.isfinite(part).all()]
    if lost:
        without = ~np.isfinite([parts[key] for key in lost]).all(axis=0)
        when = ", ".join(f"{time:g}" for time in np.unique(flat[without]))
        for key in lost:
            parts[key] = np.where(np.isfinite(parts[key]), parts[key], np.nan)
        warnings.warn(
            f"The availability has no rate at {when}, given as nan: just "
            "after, the failures, repairs or replacements of "
            f"{', '.join(map(repr, lost))} come at a rate without end (as "
            "those of a life or repair time of shape under 1 do). Ask for "
            "the rate a little later.",
            stacklevel=outside_level(),
        )
    keys = list(rbd.components) + [
        key for key in {**parts, **split} if key not in rbd.components
    ]
    node_rate: Dict[Hashable, np.ndarray] = {}
    rate = np.zeros(len(flat))
    node_jumps: Dict[Hashable, np.ndarray] = {}
    jumps = np.zeros(len(jump_times))
    for key in keys:
        part = np.asarray(parts.get(key, np.zeros(len(flat))), dtype=float)
        node_rate[key] = part
        rate = rate + part
        part = np.asarray(
            split.get(key, np.zeros(len(jump_times))), dtype=float
        )
        node_jumps[key] = part
        jumps = jumps + part

    def shaped(values: np.ndarray):
        if np.ndim(x) == 0:
            return float(values[0])
        return values.reshape(times.shape)

    return RateBreakdown(
        x=shaped(flat),
        rate=shaped(rate),
        node_rate={node: shaped(v) for node, v in node_rate.items()},
        jump_times=jump_times,
        jumps=jumps,
        node_jumps=node_jumps,
    )


def barlow_proschan_importance(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    window,
    state,
) -> dict:
    """See ``RepairableRBD.barlow_proschan_importance``."""
    if window is None:
        if state is not None:
            raise ValueError(
                "state is where the components start from, for the "
                "shares over a window: give its length (window). The "
                "long-run shares do not depend on it."
            )
        terms, _ = _long_run._outage_terms(rbd, working_nodes, broken_nodes)
        parts: Dict[Any, Any] = {node: 0.0 for node in rbd.components}
        for cause, term in terms:
            parts[cause] = parts.get(cause, 0.0) + term
        scalar = True
    else:
        ends = nonnegative_times(window)
        if np.any(ends <= 0.0):
            raise ValueError(
                "A window must be a positive length of time, got "
                f"{window!r}."
            )
        windows, flat, _, counts, _, _ = _windows._window(
            rbd,
            window,
            working_nodes,
            broken_nodes,
            "p",
            state=state,
            causes=True,
        )
        _in_step.warn_counts(rbd)
        caused = counts["caused"]
        parts = {
            key: np.asarray(caused.get(key, np.zeros(len(flat))), dtype=float)
            for key in [*rbd.components, *caused]
        }
        scalar = np.ndim(window) == 0
    total: Any = 0.0
    for value in parts.values():
        total = total + np.asarray(value, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = {
            key: np.where(
                total > 0.0, np.asarray(value, dtype=float) / total, np.nan
            )
            for key, value in parts.items()
        }
    if scalar:
        return {
            key: float(np.ravel(value)[0]) for key, value in shares.items()
        }
    return {
        key: np.asarray(value).reshape(windows.shape)
        for key, value in shares.items()
    }


def joint_importance(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    window,
    state,
) -> dict:
    """See ``RepairableRBD.joint_importance``."""
    timed = {
        key: value
        for key, value in (("x", x), ("window", window), ("state", state))
        if value is not None
    }
    if _ccf_groups._own_chains(rbd):
        # Each pair conditioned on its states through the groups' chains
        # (#317, see ``RepairableRBD._ccf_measure``), as the other measures
        # are: refused where their chains do not cover the groups.
        _ccf_groups._require_ccf_long_run(rbd)
        if timed:
            return Pairs(
                _importance_over_time(
                    rbd,
                    _importance_time.Spec(_importance_time.JOINT),
                    working_nodes,
                    broken_nodes,
                    x,
                    window,
                    state,
                )
            )
        return Pairs(
            _ccf_groups._ccf_long_run_measure(
                rbd, _importance_time.JOINT, working_nodes, broken_nodes
            )
        )
    held = {*(working_nodes or ()), *(broken_nodes or ())}

    def birnbaum(working, broken):
        # The node of a pair that is held has no state of its own.
        mine = (working | broken) - held
        if state is not None:
            timed["state"] = _importance_time._without(state, mine)
        return rbd.birnbaum_importance(
            sorted(working, key=str), sorted(broken, key=str), **timed
        )

    with rbd._sharing_curves():
        return rbd._joint_pairs(birnbaum, working_nodes, broken_nodes)


#: The most common-cause groups whose shares of the PFDavg ``pfd_breakdown``
#: splits: each group's share is its Shapley value, over every subset of
#: the groups (a diagram rebuilt for each).
MAX_PFD_GROUPS = 8


def _require_pfd_groups(rbd) -> None:
    """Raise if ``pfd_breakdown`` cannot split the common cause among
    this diagram's groups (more than ``MAX_PFD_GROUPS``)."""
    if len(rbd.ccf_groups) > MAX_PFD_GROUPS:
        raise NotImplementedError(
            f"The diagram has {len(rbd.ccf_groups)} common-cause groups, "
            "and pfd_breakdown splits the common-cause share among at "
            f"most {MAX_PFD_GROUPS}, as yet (each subset of them is worked "
            "out). For their total, ask for mean_unavailability() and take "
            "off that of the diagram without them."
        )
    for group in rbd.ccf_groups:
        for member in group.members:
            if _constant_rate(rbd.components[member].reliability) is None:
                raise NotImplementedError(
                    f"Common-cause group {list(group.members)}: without its "
                    "shared causes, whose share of the whole pfd_breakdown "
                    "finds so, a member is left its own life and the shocks "
                    "that fail it alone, which it takes together for an "
                    f"exponential life, and that of member {member!r} is "
                    "not. For the group's share, take mean_unavailability() "
                    "of the diagram without it off that with it."
                )


def _with_shared_causes(rbd, kept: Collection[int]):
    """``rbd`` rebuilt with only the common-cause groups at the places
    ``kept`` in ``rbd.ccf_groups``: the other groups' members keep their
    own causes (an exponential life at their own cause's rate, see
    ``_ccf_groups._own_cause``), and their shared causes never strike."""
    from repyability.rbd.helper_classes import PerfectReliability
    from repyability.rbd.repairable_rbd import RepairableRBD

    from ._sensitivity import _as_spec

    components = dict(rbd._init_args["components"])
    groups = []
    for place, group in enumerate(rbd.ccf_groups):
        if place in kept:
            groups.append(group)
            continue
        for member in group.members:
            own = _ccf_groups._own_cause(rbd, group, member)
            spec = _as_spec(components[member])
            assert spec is not None
            components[member] = {
                **spec,
                "reliability": (
                    Exponential.from_params([own])
                    if own > 0.0
                    else PerfectReliability
                ),
            }
    return RepairableRBD(
        **{**rbd._init_args, "components": components, "ccf_groups": groups}
    )


def _aumann_shapley(rbd, working, broken) -> Dict[Hashable, float]:
    """Each component's share of the long-run unavailability of ``rbd``,
    a diagram without common-cause groups (see ``pfd_breakdown``).

    At each point the long-run values average over (a time of
    ``_long_run_grid``, or a state of the repair crews' chain) the
    components are independent, and the system's unavailability ``Q`` is
    multilinear in theirs, ``q``. Each component's share there is its
    Aumann-Shapley value, ``q_i`` times the integral over ``s`` from 0 to
    1 of ``dQ/dq_i`` at ``s q``: the shares add up to ``Q(q) - Q(0) =
    Q(q)``, and each term of ``Q``'s expansion in products of the ``q``
    is shared equally among the components in it. ``dQ/dq_i`` is
    Birnbaum's measure, a polynomial in ``s`` of degree below the number
    of components, so Gauss-Legendre's rule integrates it exactly."""
    probabilities, failures, weights = _long_run._long_run_unavailabilities(
        rbd, working, broken
    )
    _, q, _ = rbd._node_pairs(probabilities, failures)
    nodes, scales = np.polynomial.legendre.leggauss(len(q) // 2 + 1)
    out = {node: 0.0 for node in rbd.components}
    for s, scale in zip(0.5 * (nodes + 1.0), 0.5 * scales):
        down = {node: s * value for node, value in q.items()}
        up = {node: 1.0 - value for node, value in down.items()}
        importance = rbd._importances(up, down)[0]
        for node in out:
            if node in q and node in importance:
                out[node] += float(
                    scale * (weights @ (q[node] * importance[node]))
                )
    return out


def pfd_breakdown(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> PFDBreakdown:
    """See ``RepairableRBD.pfd_breakdown``."""
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    _require_pfd_groups(rbd)
    total = float(rbd.mean_unavailability(working, broken))
    count = len(rbd.ccf_groups)
    plain = _with_shared_causes(rbd, ()) if count else rbd
    components = _aumann_shapley(plain, working, broken)
    independent = float(sum(components.values()))
    groups: Dict[Any, float] = {}
    if count:
        # Each group's Shapley value in the fall of the PFDavg from the
        # diagram without shared causes to the diagram with them all.
        value = {0: independent, 2**count - 1: total}
        for subset in range(1, 2**count - 1):
            kept = [j for j in range(count) if (subset >> j) & 1]
            value[subset] = float(
                _with_shared_causes(rbd, kept).mean_unavailability(
                    working, broken
                )
            )
        weight = [
            math.factorial(k)
            * math.factorial(count - k - 1)
            / math.factorial(count)
            for k in range(count)
        ]
        for j, group in enumerate(rbd.ccf_groups):
            share = 0.0
            for subset in range(2**count):
                if not (subset >> j) & 1:
                    size = bin(subset).count("1")
                    share += weight[size] * (
                        value[subset | (1 << j)] - value[subset]
                    )
            groups[tuple(group.members)] = share
    if count:
        common = total - independent
    else:
        # No shared causes: the PFDavg without them is the PFDavg itself,
        # exactly, whatever the last bits of the components' sum.
        independent, common = total, 0.0
    parts: Dict[Hashable, float] = dict(components)
    parts.update(groups)
    fractions = {
        key: (part / total if total > 0.0 else math.nan)
        for key, part in parts.items()
    }
    return PFDBreakdown(
        pfd_avg=total,
        independent=independent,
        common_cause=common,
        components=components,
        groups=groups,
        fractions=fractions,
    )


def importances(
    rbd, working_nodes, broken_nodes, x, window, state, simulate: bool
):
    """``RepairableRBD.importances``: every measure's own method, called
    with the arguments given (the Barlow-Proschan importance takes no
    ``x``, and a ``state`` with a ``window`` alone), gathered in a table."""
    from repyability.rbd import _importances

    given = {
        "working_nodes": working_nodes,
        "broken_nodes": broken_nodes,
        "window": window,
        "state": state,
        "x": x,
    }

    def call(name: str):
        mine = dict(given)
        if name == "barlow_proschan_importance":
            del mine["x"]
            if window is None:
                del mine["state"]
        return lambda: getattr(rbd, name)(**mine)

    calls = {
        name: call(name)
        for name in _importances.MEASURES
        if name != "structural_importance"
    }
    calls["structural_importance"] = lambda: rbd.structural_importance(
        working_nodes, broken_nodes
    )
    # Over time, the measures ask for the same curves: each built once.
    with rbd._keeping_curves():
        return _importances.table(rbd, calls, simulate)
