"""A ``RepairableRBD``'s values over time from its components' curves: the
availability, unavailability and failure frequency at points
(``point_availability``, ``point_unavailability``, ``failure_frequency``)
and the first two over missions (``mission_availability``,
``mission_unavailability``), and the expected failures, events and cost
in a window (``expected_failures``, ``expected_events``,
``expected_cost``), integrated on coarse pieces (``_quadrature``). The
methods of ``RepairableRBD`` of those names call these.
"""

import math
import warnings
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import (
    _ccf_groups,
    _curves,
    _in_step,
    _measures,
    _near_a_guarantee,
    _quadrature,
    _requirements,
    _shutdowns,
    _unplanned,
)
from repyability.rbd._chain_transient import CrewNodeEvents
from repyability.rbd._common import (
    _crew_salaries,
    _crew_salaries_to,
    _discount_rate,
    _discounted_accrual,
    _horizons,
    _matched,
    _present_horizon,
    _shaped,
)
from repyability.rbd._point_availability import (
    Atoms,
    SystemCurve,
    curve_breaks,
    curve_jumps,
    integrated,
)
from repyability.rbd._spec import _mean_cost
from repyability.rbd._tally import (
    _CATEGORIES,
)
from repyability.rbd.results import (
    ExpectedCost,
    ExpectedEvents,
)
from repyability.rbd.routes import refusal
from repyability.utils.checks import (
    nonnegative_times,
    structure_method,
)
from repyability.utils.vectors import ROUNDED, just_after, on_dates, outside
from repyability.utils.wrappers import outside_level

if TYPE_CHECKING:
    pass


#: How much further than the last time asked for the curves of a rate are
#: followed, as a share of it: a few of their steps (each a 1024th of it at
#: most), from which the rate just after a replacement at that time is read.
_AHEAD = 2.0**-8

#: How closely a component's chance of being up is known, as one less its
#: chance of being down (some tens of its roundings); and the chance of its
#: being up below which a system's failures while it is up are asked whether
#: that has cost them their digits.
_UP_DIGITS = 1e-14
_SCARCELY_UP = 1e-10


class _Instants(NamedTuple):
    """The instants before ``stop`` at which something happens to the nodes
    at an exact time (see ``_instants``): the ``first`` and the ``last`` of
    the times that the nodes' curves give each, and how ``near`` to those
    another time is the same instant."""

    first: np.ndarray
    last: np.ndarray
    near: np.ndarray
    stop: float

    def at(self, times: np.ndarray) -> np.ndarray:
        """The time that each of ``times``, of the nodes' events, is taken
        at: the ``last`` of its instant (inf, if that is not before
        ``stop``)."""
        return np.append(self.last, np.inf)[np.searchsorted(self.last, times)]

    def joined(self, atoms: Dict[Hashable, Atoms]) -> Dict[Hashable, Atoms]:
        """The nodes' ``atoms`` with those at one instant at one time."""
        return {
            node: own._replace(times=self.at(own.times))
            for node, own in atoms.items()
        }


class _Jumps(NamedTuple):
    """What the system does at the times its nodes fail or are taken down
    at exact times (see ``_atom_groups``): the times, the probability at
    each that the system fails there, that a planned outage takes it down
    there, and that a unit put into service there, dead on arrival, fails
    it (``arriving``), and how much its point availability there falls with
    the first two (``drop``); if asked for, each node's part in the
    failures (``caused``), both kinds."""

    times: np.ndarray
    failures: np.ndarray
    planned: np.ndarray
    arriving: np.ndarray
    drop: np.ndarray
    caused: Optional[dict] = None


def point_availability(
    rbd,
    x,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
):
    """See ``RepairableRBD.point_availability``."""
    return _point(rbd, x, working_nodes, broken_nodes, method, state)


def point_unavailability(
    rbd,
    x,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
):
    """See ``RepairableRBD.point_unavailability``."""
    return _point(
        rbd, x, working_nodes, broken_nodes, method, state, "down_at"
    )


def failure_frequency(
    rbd,
    x,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    state,
):
    """See ``RepairableRBD.failure_frequency``."""
    return _point(
        rbd, x, working_nodes, broken_nodes, "p", state, "intensity", _AHEAD
    )


def vesely_rate(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    x,
    state,
):
    """See ``RepairableRBD.vesely_rate``."""
    held = (working_nodes, broken_nodes)
    if x is None:
        if state is not None:
            raise ValueError(
                "state is where the components start from, for the rate at "
                "times: give them (x). The long-run rate does not depend on "
                "it."
            )
        return float(
            _measures.vesely_rate(
                rbd.system_failure_frequency(*held),
                rbd.mean_availability(*held),
            )
        )
    with rbd._sharing_curves():
        frequency, up = (
            np.asarray(_point(rbd, x, *held, "p", state, value, _AHEAD))
            for value in ("intensity", "at")
        )
        rate = np.array(_measures.vesely_rate(frequency, up))
        scarce = (up < _SCARCELY_UP) & ((up > 0.0) | (frequency > 0.0))
        if scarce.any():
            times = np.asarray(x, dtype=float)[scarce]
            most = _point(rbd, times, *held, "p", state, "at_most", _AHEAD)
            lost = most > 1.001 * up[scarce]
            rate[scarce] = np.where(lost, np.nan, rate[scarce])
            if lost.any():
                warnings.warn(
                    "There is no rate of failing while up at x = "
                    f"{times[lost].tolist()}, given as nan: the chance that "
                    "the system is up then is so small that it is lost in "
                    "the rounding of the chance that a component is down.",
                    stacklevel=outside_level(),
                )
    return float(rate) if np.ndim(x) == 0 else rate


def _point(
    rbd,
    x,
    working_nodes,
    broken_nodes,
    method,
    state,
    value: str = "at",
    ahead: float = 0.0,
):
    """The system's ``value`` at each time ``x`` (see ``_system_at``), its
    curves followed past the last of them by ``ahead`` of it."""
    times = nonnegative_times(x)
    working_nodes, broken_nodes = rbd._held_nodes(working_nodes, broken_nodes)
    horizon = float(times.max()) if times.size else 0.0
    # (A date a rounding after the last of them is at it: ``at_instants``.)
    horizon = just_after(horizon * (1.0 + ahead))
    states = _curves._states(rbd, state, working_nodes | broken_nodes)
    system_at, curves, _ = _system_at(
        rbd, horizon, working_nodes, broken_nodes, method, states, value, True
    )
    values = system_at(at_instants(curves, times.ravel()))
    if np.ndim(x) == 0:
        return float(values[0])
    return values.reshape(times.shape)


def at_instants(curves, times: np.ndarray) -> np.ndarray:
    """``times`` as the values of ``curves`` there are read: just after what
    happens at the instant of each (see ``vectors.on_dates``)."""
    # A curve with no jumps of its own to give gives its breaks, and with
    # them the last time it is asked for, which is no date: so ask past what
    # `on_dates` looks at.
    stop = just_after(just_after(float(times.max()))) if times.size else 0.0
    jumps = [curve_jumps(c, 0.0, stop) for c in curves]
    return on_dates(times, np.concatenate([np.empty(0), *jumps]))


def _counted_to(rbd, curves: dict, ends: np.ndarray) -> np.ndarray:
    """``ends``, of windows, as what falls in each is counted to: one that
    is a rounding after something happens, to one of the nodes (whose
    ``curves`` say when) or at a date of the diagram's own, is at that (see
    ``vectors.outside``)."""
    if not ends.size:
        return ends
    stop = just_after(float(ends.max()))
    dates = [np.empty(0)]
    dates += [shut.starts(stop) for shut in rbd._shutdowns.values()]
    dates += [np.array([upgrade.at]) for upgrade in rbd._upgrades.values()]
    for curve in curves.values():
        # (A component whose jobs wait for a crew has no dates.)
        if not isinstance(curve, CrewNodeEvents):
            dates += [curve_breaks(curve, 0.0, stop), curve.atoms(stop).times]
    return outside(ends, np.concatenate(dates))


#: What a value asked for at a time is called.
_ASKED = {
    "at": "probability of working",
    "down_at": "probability of being down",
    "intensity": "failure frequency",
}


def _system_at(
    rbd,
    horizon,
    working_nodes,
    broken_nodes,
    method,
    states,
    value: str = "at",
    asked: bool = False,
):
    """The system's point availability over ``[0, horizon]``, as a function
    of the times (with ``value`` ``"down_at"`` its unavailability, and with
    ``"intensity"`` its failures per unit of time, as a curve's methods of
    those names give them, and with ``"at_most"`` the most it may be, see
    ``_up_at_most``; of the times ``asked`` for, it warns where a component
    is not followed closely, see ``_near_a_guarantee``); the curves whose
    bends its integral's pieces follow; and the crews' curve, where a
    component can wait for a crew (else None)."""
    _shutdowns.require_over_time(rbd)
    forced = working_nodes | broken_nodes
    counts = value == "intensity"
    crew = None
    pieces: list
    if rbd._crews_couple():
        crew = _curves._crew_curve(
            rbd, horizon, working_nodes, broken_nodes, method, states, counts
        )
        system_at, pieces = _of_chain(crew, value), [crew]
    elif rbd._joint_groups:
        grouped = _ccf_groups._groups_curve(
            rbd, horizon, working_nodes, broken_nodes, method, states, counts
        )
        system_at, pieces = _of_chain(grouped, value), [grouped]
    else:
        curves = _curves._availability_curves(
            rbd, horizon, forced, counts, state=states
        )
        of_nodes: Dict[str, Callable] = {
            "at": partial(_curves._curves_at, method=method),
            "down_at": _curves._curves_down_at,
            "intensity": _failing,
            "at_most": _up_at_most,
        }

        def system_at(x):
            held = working_nodes, broken_nodes
            values = of_nodes[value](rbd, curves, x, *held)
            if asked and value in _ASKED:
                _near_a_guarantee.warn(
                    curves,
                    x,
                    values,
                    lambda of, at: of_nodes[value](rbd, of, at, *held),
                    _ASKED[value],
                )
            return values

        pieces = list(curves.values())
    if counts:
        _requirements._require_failure_rates(rbd, forced)
    return system_at, pieces, crew


def _critical_at(
    rbd, curves: dict, x: np.ndarray, working_nodes, broken_nodes, crew=None
) -> tuple:
    """At each time ``x``, in one pass of the structure: each of the
    ``curves``' nodes' probability of being down, its Birnbaum importance
    (0 for one a shut holds off line, which changes nothing then) and the
    system's unavailability; and with the crews' chain or common-cause
    groups (``crew``), the rate at which their own components fail the
    system, and each of those's probability of being down (else None and
    none)."""
    failed = _curves._nodes_down_at(curves, x)
    if crew is not None:
        up = {node: 1.0 - q for node, q in failed.items()}
        importance, _, fails, rate, own = crew.evaluate(up, x, failed)
        return failed, importance, fails, rate, own
    importance, _, fails, _, _ = rbd._importances(
        *_filled_pair(rbd, failed, len(x), working_nodes, broken_nodes)
    )
    importance = _shutdowns.held_importance(curves, importance, x)
    return failed, importance, fails, None, {}


def _of_chain(curve, value: str) -> Callable:
    """The ``value`` of a system whose components are followed together
    (see ``_system_at``)."""
    if value == "at_most":
        return lambda x: curve.at(x) + _UP_DIGITS
    return getattr(curve, value)


def _up_at_most(
    rbd, curves: dict, x: np.ndarray, working_nodes, broken_nodes
) -> np.ndarray:
    """The most that the system's chance of being up at each time ``x`` may
    be, its nodes' known only to ``_UP_DIGITS``."""
    failed = _curves._nodes_down_at(curves, x)
    fewer = {
        node: np.maximum(q - _UP_DIGITS, 0.0) for node, q in failed.items()
    }
    pair = _filled_pair(rbd, fewer, len(x), working_nodes, broken_nodes)
    return rbd._importances(*pair)[1]


def _failing(
    rbd,
    curves: dict,
    x: np.ndarray,
    working_nodes=frozenset(),
    broken_nodes=frozenset(),
    crew=None,
) -> np.ndarray:
    """The system's failures per unit of time at each time ``x``, but for
    those at exact times: each of the ``curves``' nodes' own (its curve's
    ``intensity``) where it is critical, ``sum_i I_B^i(x) w_i(x)``, and
    with ``crew``, those of the chain's components, at their rate in each of
    its states. It is the rate of change of ``_window_counts``'s
    ``"failures"``."""
    x = np.asarray(x, dtype=float)
    flat = x.ravel()
    _, importance, _, rate, _ = _critical_at(
        rbd, curves, flat, working_nodes, broken_nodes, crew
    )
    total = np.zeros(flat.shape)
    if rate is not None:
        total += rate
    intensities = _curves._of_each(curves, lambda c: c.intensity(flat))
    for node, intensity in intensities.items():
        critical = np.asarray(importance[node], dtype=float)
        at_once = np.isinf(intensity) & (critical == 0.0)
        with np.errstate(invalid="ignore"):
            rates = np.where(critical == 0.0, 0.0, critical * intensity)
        if at_once.any():
            # Its density starts infinite (a Weibull life of shape under 1,
            # at 0), as it starts to be critical.
            rates[at_once] = _just_after(
                rbd,
                curves,
                node,
                flat[at_once],
                working_nodes,
                broken_nodes,
                crew,
            )
        total += rates
    return total.reshape(x.shape)


def _just_after(
    rbd, curves, node, x, working_nodes, broken_nodes, crew
) -> np.ndarray:
    """The limit, just after each time ``x``, of the system's failures per
    unit of time by a node whose own rate is infinite at ``x`` while it is
    not critical. The rate falls from there, and its importance rises, as
    powers of the time since, so their product does: it is read at two
    times since, both far less than any time the models tell apart. One
    that is the same at both is the limit; one that grows with the time
    since starts at 0, and one that falls at infinity. ``nan`` where that
    cannot be told: a product between, or one that is no number."""
    zero = x == 0.0
    products = []
    for tiny, share in ((1e-250, 2.0**-44), (1e-150, 2.0**-30)):
        at = np.where(zero, tiny, x * (1.0 + share))
        _, importance, _, _, _ = _critical_at(
            rbd, curves, at, working_nodes, broken_nodes, crew
        )
        with np.errstate(all="ignore"):
            products.append(
                np.asarray(importance[node], dtype=float)
                * np.asarray(curves[node].intensity(at), dtype=float)
            )
    first, later = products
    with np.errstate(all="ignore"):
        growth = np.log(later / first)
    # The same but for the rounding, and the powers of the times beyond
    # the first; or as far apart as other powers of them are.
    limit = np.select(
        [first == 0.0, np.abs(growth) <= 1e-3, growth > 0.05, growth < -0.05],
        [0.0, first, 0.0, np.inf],
        np.nan,
    )
    unknown = np.isnan(first) | np.isnan(later) | np.isinf(first)
    return np.where(unknown, np.nan, limit)


def mission_availability(
    rbd,
    t,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
):
    """See ``RepairableRBD.mission_availability``."""
    return _mission(rbd, t, working_nodes, broken_nodes, method, state)


def mission_unavailability(
    rbd,
    t,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
):
    """See ``RepairableRBD.mission_unavailability``."""
    return _mission(
        rbd, t, working_nodes, broken_nodes, method, state, down=True
    )


def _mission(rbd, t, working_nodes, broken_nodes, method, state, down=False):
    """``mission_availability``, or with ``down``,
    ``mission_unavailability`` (#237)."""
    windows = nonnegative_times(t)
    working_nodes, broken_nodes = rbd._held_nodes(working_nodes, broken_nodes)
    ends = windows.ravel()
    horizon = float(ends.max()) if ends.size else 0.0
    states = _curves._states(rbd, state, working_nodes | broken_nodes)
    system_at, pieces, crew = _system_at(
        rbd,
        horizon,
        working_nodes,
        broken_nodes,
        method,
        states,
        "down_at" if down else "at",
    )
    if crew is not None and not crew.nested:
        # The crews' chain integrates it exactly.
        totals = crew.integral(ends, down)
    else:
        totals = _integrated(
            rbd, system_at, pieces, ends, horizon, relative=down
        )
    averages = np.empty(len(ends))
    positive = ends > 0.0
    averages[positive] = totals[positive] / ends[positive]
    if not positive.all():
        averages[~positive] = system_at(np.zeros(1))[0]
    if np.ndim(t) == 0:
        return float(averages[0])
    return averages.reshape(windows.shape)


def _integrated(
    rbd,
    system_at,
    curves: list,
    ends: np.ndarray,
    horizon: float,
    relative: bool = False,
    rate: float = 0.0,
) -> np.ndarray:
    """The integral from 0 to each of ``ends`` of the system's point
    availability, ``system_at``, from its nodes' ``curves`` (over the
    pieces of ``_quadrature``, and settling into a constant or a period
    it is extended over: see ``mission_availability``). With
    ``relative``, to a tolerance relative to the integral itself: for an
    unavailability, small, and changing in closed form faster than the
    grids (#237). With a ``rate`` above 0 each moment is weighed by
    ``exp(-rate * t)``, the present value of a steady value earned while
    the system works (``expected_npv``); the settled level and the cycles
    after it are summed in closed form."""
    from repyability.rbd._curves import _MISSION_POINTS, _settling

    # After ``settle`` the system's availability is constant, or repeats
    # with ``period``: it is integrated up to ``reach``, and extended.
    settle, period = _settling(curves)
    reach = min(horizon, settle if period is None else settle + period)
    beyond = ends > reach
    fixed = [ends[~beyond]]
    if period is not None and beyond.any():
        cycles = np.floor((ends[beyond] - settle) / period)
        rest = ends[beyond] - settle - cycles * period
        rest = np.clip(rest, 0.0, period)
        fixed += [np.array([settle]), settle + rest]

    def estimate(a, b):
        x, half = _quadrature.points(a, b)
        values = system_at(x)
        if rate:
            values = values * np.exp(-rate * x)
        return {"up": _quadrature.summed(values, half)}

    try:
        edges, finest = _quadrature.pieces(
            curves, np.concatenate(fixed), reach, _MISSION_POINTS
        )
        edges, integrals = _quadrature.refined(
            estimate,
            edges,
            finest,
            _MISSION_POINTS,
            relative=("up",) if relative else (),
        )
    except _quadrature.TooMany as error:
        raise NotImplementedError(
            f"Integrating the availability over [0, {reach}] takes "
            f"{error.count} pieces (the components' curves bend that "
            "often), more than the limit: estimate it by simulation, "
            "with availability()."
        ) from None
    running = _quadrature.running(integrals.get("up"), len(edges) - 1)

    def uptime(x):
        return running[np.searchsorted(edges, x)]

    totals = np.empty(len(ends))
    totals[~beyond] = uptime(ends[~beyond])
    if beyond.any():
        if period is None:
            level = system_at(np.array([horizon]))[0]
            span = ends[beyond] - reach
            # The level's integral from ``reach``: exp(-rate reach)
            # (1 - exp(-rate span)) / rate, or ``span`` undiscounted.
            weight = (
                span
                if not rate
                else math.exp(-rate * reach) * -np.expm1(-rate * span) / rate
            )
            totals[beyond] = uptime(reach) + weight * level
        else:
            base = uptime(settle)
            if rate:
                # Each cycle is worth exp(-rate period) of the one
                # before: a geometric sum.
                q = math.exp(-rate * period)
                repeats = -np.expm1(-rate * period * cycles) / -math.expm1(
                    -rate * period
                )
                totals[beyond] = (
                    base
                    + (uptime(reach) - base) * repeats
                    + q**cycles * (uptime(settle + rest) - base)
                )
            else:
                totals[beyond] = (
                    base
                    + cycles * (uptime(reach) - base)
                    + (uptime(settle + rest) - base)
                )
    return totals


def _window(
    rbd,
    t,
    working_nodes,
    broken_nodes,
    method: str,
    nodes: bool = False,
    setups: bool = False,
    state=None,
    causes: bool = False,
):
    """The windows ``t`` checked, their ends as what falls in them is
    counted to (flat; see ``_counted_to``), and the nodes' curves and
    the system's expected events over them (see ``_window_counts``): the
    forced nodes have no curves. With ``setups``, the stops of each
    maintenance group with a set-up cost are counted too; with
    ``causes``, the system failures each node (or common cause)
    causes."""
    method = structure_method(method)
    _shutdowns.require_over_time(rbd)
    windows = nonnegative_times(t)
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    forced = working | broken
    ends = windows.ravel()
    horizon = float(ends.max()) if ends.size else 0.0
    states = _curves._states(rbd, state, forced)
    groups = None
    if setups:
        groups = {
            name: [node for node in spec.members if node not in forced]
            for name, spec in rbd._maintenance.items()
            if spec.setup_cost
        }
    if rbd._crews_couple() or rbd._joint_groups:
        together = (
            _curves._crew_window
            if rbd._crews_couple()
            else _curves._groups_window
        )

        def counted(to):
            return together(
                rbd, to, working, broken, method, states, nodes, groups, causes
            )

        # (The curves, which say when things happen, come with the counts.)
        curves, counts = counted(ends)
        to = _counted_to(rbd, curves, ends)
        if np.any(to != ends):
            curves, counts = counted(to)
        return windows, to, curves, counts, working, broken
    curves = _curves._availability_curves(
        rbd, horizon, forced, counts=True, state=states
    )
    ends = _counted_to(rbd, curves, ends)
    counts = _window_counts(
        rbd,
        curves,
        ends,
        working,
        broken,
        nodes=nodes,
        groups=groups,
        causes=causes,
    )
    return windows, ends, curves, counts, working, broken


def expected_failures(
    rbd,
    t,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
):
    """See ``RepairableRBD.expected_failures``."""
    windows, _, _, counts, _, _ = _window(
        rbd, t, working_nodes, broken_nodes, method, state=state
    )
    _in_step.warn_counts(rbd)
    return _shaped(counts["failures"], t, windows)


def expected_events(
    rbd,
    t,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
) -> ExpectedEvents:
    """See ``RepairableRBD.expected_events``."""
    windows, ends, curves, counts, working, broken = _window(
        rbd, t, working_nodes, broken_nodes, method, nodes=True, state=state
    )
    _in_step.warn_counts(rbd)
    node_events = _curves._of_each(curves, lambda curve: curve.events(ends))
    zero = np.zeros(len(ends))

    def shaped(values) -> Any:
        return _shaped(values, t, windows)

    def per_node(key: str) -> dict:
        # Each node's own array: components that share a curve share its
        # counts (see ``_curves._of_each``), which the result must not.
        return {
            node: shaped(
                np.array(node_events[node][key] if node in curves else zero)
            )
            for node in rbd.components
        }

    down = {
        node: (
            counts["downtime"][node]
            if node in curves
            else (windows.ravel() if node in broken else zero)
        )
        for node in rbd.components
    }
    downtime = {node: shaped(values) for node, values in down.items()}
    system_down = counts["down"]
    split = _split(rbd, curves, ends, working, broken, system_down)
    planned_fields: dict = {}
    if split is not None:
        unplanned, failed = split
        node_unplanned = {
            node: failed.get(node, down[node]) for node in rbd.components
        }
        planned_fields = dict(
            system_planned_downtime=shaped(
                np.maximum(system_down - unplanned, 0.0)
            ),
            system_unplanned_downtime=shaped(
                np.minimum(unplanned, system_down)
            ),
            node_planned_downtime={
                node: shaped(np.maximum(down[node] - value, 0.0))
                for node, value in node_unplanned.items()
            },
            node_unplanned_downtime={
                node: shaped(np.minimum(value, down[node]))
                for node, value in node_unplanned.items()
            },
        )
    return ExpectedEvents(
        window=shaped(windows.ravel()),
        system_failures=shaped(counts["failures"]),
        system_planned_outages=shaped(counts["planned"]),
        system_downtime=shaped(system_down),
        node_failures=per_node("failures"),
        node_corrective=per_node("corrective"),
        node_preventive=per_node("preventive"),
        node_inspections=per_node("inspections"),
        node_downtime=downtime,
        shutdowns=shaped(_shutdowns.started_before(rbd, ends)),
        **planned_fields,
    )


def _split(rbd, curves, ends, working, broken, system_down):
    """The system's expected time down unplanned to each of ``ends``, and
    each component's time failed where it differs from its downtime (see
    ``_unplanned.window_split``); all the downtime without planned
    outages; None where the exact methods cannot tell them apart, or, with
    a warning, where the integrals would take too many pieces."""
    if not _unplanned.takes_planned_outages(rbd):
        return system_down, {}
    if refusal(partial(_unplanned.require_split, rbd)) is not None:
        return None
    try:
        return _unplanned.window_split(rbd, curves, ends, working, broken)
    except NotImplementedError as error:
        warnings.warn(
            "The planned and the unplanned downtime are left out (None): "
            f"{error}",
            stacklevel=outside_level(),
        )
        return None


def expected_cost(
    rbd,
    t,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
    *,
    discount_rate: float,
    cells: Optional[dict] = None,
) -> ExpectedCost:
    """See ``RepairableRBD.expected_cost``: this diagram's own costs
    (``_own_cost``), and its nested diagrams', each labelled with where
    it falls (see ``_nested_costs``). With ``cells`` (a dict), it is
    filled with each component's cost by category, ``{(node, category):
    values}``, as ``expected_npv``'s cash-flow table needs."""
    from repyability.rbd import _nested_costs

    own = _own_cost(
        rbd,
        t,
        working_nodes,
        broken_nodes,
        method,
        state,
        discount_rate=discount_rate,
        cells=cells,
    )
    nested = _nested_costs.priced(rbd)
    if not nested:
        return own
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    _nested_costs.require(rbd, working | broken)
    windows = nonnegative_times(t)
    ends = windows.ravel()
    states = _curves._states(rbd, state, working | broken)
    rate = _discount_rate(discount_rate)
    mean = np.ravel(own.mean).astype(float)
    categories = {
        category: np.ravel(own.by_category[category]).astype(float)
        for category in _CATEGORIES
    }
    components = {
        node: np.ravel(values).astype(float)
        for node, values in own.by_component.items()
    }
    for category, label, values in _nested_costs.window_parts(
        rbd, ends, rate, working, broken, states
    ):
        values = np.ravel(values)
        mean = mean + values
        categories[category] = categories[category] + values
        components[label] = components.get(label, 0.0) + values
        if cells is not None:
            cell = (label, category)
            cells[cell] = cells.get(cell, 0.0) + values
    return ExpectedCost(
        window=own.window,
        mean=_shaped(mean, t, windows),
        by_category={
            category: _shaped(values, t, windows)
            for category, values in categories.items()
        },
        by_component={
            label: _shaped(values, t, windows)
            for label, values in components.items()
        },
        acquisition_cost=rbd.acquisition_cost,
        discount_rate=own.discount_rate,
    )


def _own_cost(
    rbd,
    t,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
    *,
    discount_rate: float,
    cells: Optional[dict] = None,
    undiscounted: Optional[dict] = None,
) -> ExpectedCost:
    """This diagram's own expected costs (see ``expected_cost``): its
    components' and its own, not its nested diagrams'. ``undiscounted``
    keeps a discounted cost's values from new (see ``_discounted_cost``)
    for the other rates it is discounted at."""
    _requirements._require_costs(rbd)
    rate = _discount_rate(discount_rate)
    if rate > 0.0 and rbd.has_costs:
        _present_horizon(
            _horizons(t, 0.0), rate, partial(_requirements._mean_lives, rbd)
        )  # warns of a rate that discounts the costs away
        return _discounted_cost(
            rbd,
            t,
            rate,
            working_nodes,
            broken_nodes,
            method,
            state,
            cells,
            undiscounted=undiscounted,
        )
    if not rbd.has_costs:
        # An acquisition cost alone: no running cost, exactly.
        windows = nonnegative_times(t)
        zero = _shaped(np.zeros(windows.size), t, windows)
        return ExpectedCost(
            window=_shaped(windows.ravel(), t, windows),
            mean=zero,
            by_category={category: zero for category in _CATEGORIES},
            by_component={},
            acquisition_cost=rbd.acquisition_cost,
        )
    windows, ends, curves, counts, working, broken = _window(
        rbd,
        t,
        working_nodes,
        broken_nodes,
        method,
        nodes=True,
        setups=True,
        state=state,
    )
    node_events = _curves._of_each(curves, lambda curve: curve.events(ends))
    categories = {category: np.zeros(len(ends)) for category in _CATEGORIES}
    by_component: Dict[Hashable, Any] = {}
    for node, node_costs in rbd.costs.items():
        own = np.zeros(len(ends))
        charges = []
        events = node_events.get(node)
        if events is not None:
            for key, category, kind in (
                ("repair_cost", "repair", "corrective"),
                ("replace_cost", "replace", "corrective"),
                ("preventive_cost", "preventive", "preventive"),
                ("inspection_cost", "inspection", "inspections"),
            ):
                if category == "replace" and node in rbd._imperfect:
                    # Minimally repaired (the only imperfect repair
                    # with exact values), it is never replaced: its
                    # repairs are charged only as repairs, as the
                    # simulation charges them.
                    continue
                if key in node_costs:
                    charges.append(
                        (
                            category,
                            _mean_cost(node_costs[key]) * events[kind],
                        )
                    )
        if "capital_cost" in node_costs:
            # An upgrade's capital cost, charged at its time whatever the
            # unit's state.
            paid = ends > rbd._upgrades[node].at
            charges.append(("capital", node_costs["capital_cost"] * paid))
        rate = node_costs.get("downtime_cost", 0.0)
        if rate:
            down = (
                counts["downtime"][node]
                if node in curves
                else (
                    windows.ravel() if node in broken else np.zeros(len(ends))
                )
            )
            charges.append(("component_downtime", rate * down))
        for category, charge in charges:
            categories[category] = categories[category] + charge
            own = own + charge
            if cells is not None:
                cell = (node, category)
                cells[cell] = cells.get(cell, 0.0) + charge
        by_component[node] = _shaped(own, t, windows)
    if rbd.downtime_cost_rate:
        categories["system_downtime"] = rbd.downtime_cost_rate * counts["down"]
    if rbd._shutdowns:
        # Each shut's cost, at its start (see _shutdowns).
        categories["shutdown"] = _shutdowns.cost_before(rbd, ends)
    if _crew_salaries(rbd):
        # The repair crews' salaries, paid from 0 whatever happens.
        categories["crews"] = _crew_salaries_to(rbd, windows.ravel())
    if "call_out" in counts:
        # A call-out crew's fees and its rate while engaged, from the
        # crews' chain (see _curves._crew_window).
        categories["crews"] = categories["crews"] + counts["call_out"]
    for name, spec in rbd._maintenance.items():
        if not spec.setup_cost:
            continue
        # Each failure or replacement of a member is a stop, but those
        # at one instant are one.
        stops = -counts["overlaps"].get(name, np.zeros(len(ends)))
        for node in spec.members:
            if node in node_events:
                stops = stops + (
                    node_events[node]["failures"]
                    + node_events[node]["preventive"]
                )
        categories["setup"] = categories["setup"] + spec.setup_cost * stops
    mean = np.zeros(len(ends))
    for values in categories.values():
        mean = mean + values
    return ExpectedCost(
        window=_shaped(windows.ravel(), t, windows),
        mean=_shaped(mean, t, windows),
        by_category={
            category: _shaped(values, t, windows)
            for category, values in categories.items()
        },
        by_component=by_component,
        acquisition_cost=rbd.acquisition_cost,
    )


def _discounted_cost(
    rbd,
    t,
    rate: float,
    working_nodes,
    broken_nodes,
    method: str,
    state,
    cells: Optional[dict] = None,
    *,
    undiscounted: Optional[dict] = None,
) -> ExpectedCost:
    """``expected_cost`` at ``t`` discounted at ``rate`` (#231): of ``C``,
    the expected cost from new, by ``_common._discounted_accrual``, what each
    stretch from one window's end to the next adds to within
    ``_DISCOUNT_TOLERANCE`` of itself. ``C`` jumps at scheduled events
    (tests, block replacements), which its pieces close in on by halves. The
    crews' salaries, paid at a steady rate, are discounted in closed form,
    outside the integral.
    ``undiscounted`` keeps ``C`` at each set of times worked out, by the
    times alone, for the other rates the same costs are discounted at,
    which ask for the same times (the first pieces' points, and the
    ends) again (#697). Its scope is one ``expected_npv`` call: one
    diagram, held nodes, method, state, ``t`` (so one horizon) and
    ``cells`` kept, the same for every rate."""
    windows = nonnegative_times(t)
    ends = windows.ravel()
    salaries = _crew_salaries(rbd)
    horizon = float(ends.max()) if ends.size else 0.0
    keys: list = []
    cell_keys: list = []

    def values(times: np.ndarray) -> np.ndarray:
        """``C`` at ``times``: its mean, each category's and each
        component's, as rows. The longest window is worked out too, so
        that every call's curves reach it, and are shared."""
        key = times.tobytes()
        found = None if undiscounted is None else undiscounted.get(key)
        if found is None:
            own: Optional[dict] = {} if cells is not None else None
            found = (
                _own_cost(
                    rbd,
                    np.append(times, horizon),
                    working_nodes,
                    broken_nodes,
                    method,
                    state,
                    discount_rate=0.0,
                    cells=own,
                ),
                own,
            )
            if undiscounted is not None:
                undiscounted[key] = found
        got, own = found
        if not keys:
            keys.extend(got.by_component)
            if own is not None:
                cell_keys.extend(own)
        rows = [got.mean]
        rows += [got.by_category[category] for category in _CATEGORIES]
        if salaries:
            # (Their present value is added in closed form below.)
            # (A call-out crew's costs, in the same category, vary with
            # the time, and are discounted with the others.)
            paid = _crew_salaries_to(rbd, np.append(times, horizon))
            crews = 1 + _CATEGORIES.index("crews")
            rows[0] = rows[0] - paid
            rows[crews] = rows[crews] - paid
        rows += [got.by_component[node] for node in keys]
        if own is not None:
            rows += [
                np.broadcast_to(own[k], got.mean.shape) for k in cell_keys
            ]
        return np.vstack([np.ravel(row)[:-1] for row in rows])

    order = np.argsort(ends, kind="stable")
    with rbd._sharing_curves():
        each, _ = _discounted_accrual(values, ends[order], rate)
    present = np.empty_like(each)
    present[:, order] = np.cumsum(each, axis=1)
    rows = iter(present)
    mean = next(rows)
    categories = {category: next(rows) for category in _CATEGORIES}
    if salaries:
        paid = _crew_salaries_to(rbd, ends, rate)
        categories["crews"] = categories["crews"] + paid
        mean = mean + paid
    components = {node: next(rows) for node in keys}
    if cells is not None:
        cells.update({k: next(rows) for k in cell_keys})
    return ExpectedCost(
        window=_shaped(ends, t, windows),
        mean=_shaped(mean, t, windows),
        by_category={
            category: _shaped(v, t, windows)
            for category, v in categories.items()
        },
        by_component={
            node: _shaped(v, t, windows) for node, v in components.items()
        },
        acquisition_cost=rbd.acquisition_cost,
        discount_rate=rate,
    )


def _filled(
    rbd, probabilities: dict, size: int, working_nodes, broken_nodes
) -> dict:
    """The nodes' ``probabilities`` (arrays of ``size``), with the input
    and output nodes, and the forced nodes held at 1 or 0, added."""
    out = dict(probabilities)
    for node in list(rbd.in_or_out) + list(working_nodes | broken_nodes):
        out[node] = np.ones(size)
    return rbd._probabilities_with_overrides(out, working_nodes, broken_nodes)


def _filled_pair(
    rbd, failures: dict, size: int, working_nodes, broken_nodes
) -> Tuple[dict, dict]:
    """The nodes' probabilities of being up and of being down, from the
    second (``failures``, arrays of ``size``), each filled as ``_filled``
    fills the first: a small probability of being down keeps its own
    digits (#237)."""
    up = {node: 1.0 - q for node, q in failures.items()}
    p = _filled(rbd, up, size, working_nodes, broken_nodes)
    held = set(p) - set(failures) | set(working_nodes) | set(broken_nodes)
    q = {node: 1.0 - p[node] if node in held else failures[node] for node in p}
    return p, q


def _instants(rbd, curves: dict, stop: float, crew=None) -> _Instants:
    """The instants before ``stop`` at which something happens to the nodes
    (or in the ``crew``'s chain) at an exact time, as their ``curves`` give
    it. Two nodes come to one instant by sums of their own (three intervals
    of 2,000 h and two of 3,000 h), which in one unit of time are the same
    float and in another a rounding apart: times within ``ROUNDED`` of each
    other are one instant, relative to the time, or to a node's interval
    where that is longer (a task due soon is due at its interval less what
    has gone of it)."""

    def past(every: float) -> float:
        """Past ``stop``, by more than what may be at it too."""
        return stop + 2.0 * ROUNDED * max(stop, every)

    own = [
        (curve.atoms(past(every)).times, every)
        for curve, every in _exact_nodes(rbd, curves)
    ]
    if crew is not None:
        every = crew.curve.period or 0.0
        own.append((crew.jump_times(past(every)), every))
    if not own:
        return _Instants(np.empty(0), np.empty(0), np.empty(0), stop)
    times = np.concatenate([t for t, _ in own])
    near = ROUNDED * np.concatenate([np.maximum(t, every) for t, every in own])
    order = np.argsort(times)
    times, near = times[order], near[order]
    apart = np.diff(times, prepend=-np.inf) > np.maximum(
        near, np.roll(near, 1)
    )
    starts = np.flatnonzero(apart)
    last = times[np.append(starts, times.size)[1:] - 1]
    keep = last < stop
    return _Instants(
        times[starts][keep],
        last[keep],
        np.maximum.reduceat(near, starts)[keep],
        stop,
    )


def _in_turn(
    importances: Callable[[dict, int], dict],
    before: dict,
    failed: dict,
    place: dict,
) -> dict:
    """The system's failures at each of some times that each node brings
    about, the nodes failing there one at a time, in the order of their
    ``place`` in the diagram: a node's own chance of failing times its
    importance, with those before it as they are once they have ``failed``
    and those after it as ``before``. ``importances(down, each)`` gives the
    nodes' for ``each`` so many states at every time in turn."""
    out = {node: np.zeros(np.shape(q)) for node, q in before.items()}
    failing = [n for n in before if np.any(failed[n] > before[n])]
    if not failing:
        return out
    down = {
        node: np.column_stack(
            [
                failed[node] if place[node] < place[one] else q
                for one in failing
            ]
        ).ravel()
        for node, q in before.items()
    }
    found = importances(down, len(failing))
    for k, node in enumerate(failing):
        own = np.broadcast_to(found[node], (len(before[node]) * len(failing),))
        rises = failed[node] - before[node]
        out[node] = rises * own[k :: len(failing)]  # noqa: E203
    return out


def _atom_groups(
    rbd,
    curves: dict,
    atoms: dict,
    instants: _Instants,
    working_nodes,
    broken_nodes,
    crew=None,
    causes: bool = False,
) -> _Jumps:
    """The system at the ``instants`` at which its nodes fail or are taken
    down at exact times (their ``atoms``, those at one instant at one time):
    a unit dead on arrival at 0, an exact lifetime, a replacement at its age
    or at a block time.

    At one time the failures come first, then the planned stops, then the
    restorations (a test that finds a unit working or renews it in no time
    is one of them). Nodes going down at one time go down together, so the
    system fails there if it is up just before and down just after them:
    since they only go down, that is the rise in its unavailability, or the
    fall in its availability, whichever is the smaller there (each a sum of
    products, which keeps a small one's precision: a system held down has
    none to lose, and does not stop). A node's
    probability of being down just before is read there (at 0, from its
    value less its own events' fall, ``drop``); just after, with the
    probabilities of its failures added, then of its planned outages. One
    node alone fails the system with the probability of its failure times
    its Birnbaum importance there.

    The units put into service then come one at a time, in the diagram's
    order, and one dead on arrival (``arriving``) fails before the next is
    in: it fails the system with that probability times its importance,
    the nodes before it as they are after the time, and those after it as
    they are once the stops are made and the shutdowns that end there have
    let go of them (``_shutdowns.let_go``).

    With limited repair crews (``crew``, see
    ``_chain_transient.CrewSystem``), the nodes are the nested RBDs, and
    the system is worked out over the crews' chain at those times; with
    common-cause groups (a ``_ccf_chain.GroupsSystem``), over the groups'
    chains, whose own jumps (``jump_times``, the tests that take a working
    member off line, #220) are planned stops too, and whose members come
    back in the same order as the other nodes (see
    ``_ccf_chain.OverTime.staged``). With ``causes``, each failure of
    the system is counted for the node whose own brings it about, the nodes
    failing together failing one at a time in the diagram's order
    (``_in_turn``), as the simulation takes them."""
    down = [
        a.times[(a.failure > 0.0) | (a.planned > 0.0) | (a.arriving > 0.0)]
        for a in atoms.values()
    ]
    if crew is not None:
        down.append(instants.at(crew.jump_times(instants.stop)))
    times = np.unique(np.concatenate(down)) if down else np.empty(0)
    times = times[times < instants.stop]
    if not times.size:
        none = {node: times for node in curves} if causes else None
        return _Jumps(times, times, times, times, times, none)
    # Just before each instant, past what happened at the one before it, and
    # just after it, before the next (what comes back at it may do so at a
    # time of its own, as near).
    k = np.searchsorted(instants.last, times)
    begins, near = instants.first[k], instants.near[k]
    just = np.maximum(begins - near, np.append(0.0, instants.last)[k])
    then = np.append(instants.first, instants.stop)[k + 1]
    over = np.minimum(times + near, np.nextafter(then, 0.0))
    over = np.where(begins > 0.0, over, times)
    at, before, failed, planned = {}, {}, {}, {}
    for node, curve in curves.items():
        value = np.asarray(curve.down_at(over.copy()), dtype=float)
        a = atoms[node]
        drop = _matched(times, a.times, a.drop)
        failing = _matched(times, a.times, a.failure)
        stopping = _matched(times, a.times, a.planned)
        at[node] = value
        before[node] = np.where(
            begins > 0.0,
            np.asarray(curve.down_at(just.copy()), dtype=float),
            np.clip(value - drop, 0.0, 1.0),
        )
        failed[node] = np.clip(before[node] + failing, 0.0, 1.0)
        planned[node] = np.clip(failed[node] + stopping, 0.0, 1.0)

    # The system up, and down, with its nodes down with the probabilities
    # ``down``, at the times ``when`` of the chains' (``chains``: the crews',
    # or the groups').
    def system(down: dict, when: np.ndarray, chains) -> tuple:
        if chains is not None:
            up = {node: 1.0 - q for node, q in down.items()}
            return chains.probabilities(up, when, down)
        return rbd._system_probabilities(
            *_filled_pair(rbd, down, len(when), working_nodes, broken_nodes)
        )

    def lost(before: tuple, after: tuple) -> np.ndarray:
        """The chance that the system is up ``before`` and down
        ``after``."""
        return np.maximum(_measures.gained(before, after), 0.0)

    def importances(down: dict, when: np.ndarray, chains) -> dict:
        if chains is not None:
            up = {node: 1.0 - q for node, q in down.items()}
            return chains.importance(up, when, down)
        return rbd._importances(
            *_filled_pair(rbd, down, len(when), working_nodes, broken_nodes)
        )[0]

    def once(*back):
        """The chains once the stops at each time are made, and the members
        ``back`` in service again."""
        return None if crew is None else crew.staged(times, just, back)

    now = system(at, times, crew)
    first = system(before, just, crew)
    after = system(failed, just, crew)
    last = system(planned, times, once())
    place = {node: k for k, node in enumerate(rbd.components)}
    caused = None
    if causes:
        caused = _in_turn(
            lambda down, each: importances(down, np.repeat(just, each), crew),
            before,
            failed,
            place,
        )
    # The units put into service, one at a time.
    arriving = np.zeros(len(times))
    dead = {
        node: _matched(times, a.times, a.arriving)
        for node, a in atoms.items()
        if a.arriving.any()
    }
    if dead:
        free = _shutdowns.let_go(curves, atoms, planned, times, just, over)
    for node, chance in dead.items():
        state = {
            other: at[other] if place[other] < place[node] else free[other]
            for other in curves
        }
        served = crew.served if crew is not None else ()
        chains = once(*(m for m in served if place[m] < place[node]))
        fails = chance * importances(state, times, chains)[node]
        arriving = arriving + fails
        if caused is not None:
            caused[node] = caused[node] + fails
    return _Jumps(
        times,
        lost(first, after),
        lost(after, last),
        arriving,
        lost(first, now),
        caused,
    )


def _system_atoms(rbd, curves: dict, stop: float, crew=None) -> Atoms:
    """This RBD's own failures and planned outages at exact times before
    ``stop``, from its nodes' ``curves`` (and its crews' chain,
    ``crew``), as a node of another (see ``Atoms``)."""
    instants = _instants(rbd, curves, stop, crew)
    atoms = instants.joined({n: c.atoms(stop) for n, c in curves.items()})
    jumps = _atom_groups(rbd, curves, atoms, instants, set(), set(), crew)
    return Atoms(
        jumps.times,
        jumps.failures,
        jumps.planned,
        np.zeros(len(jumps.times)),
        jumps.drop,
        jumps.arriving,
    )


def _exact_nodes(rbd, curves: dict) -> Iterator[Tuple[Any, float]]:
    """The curve of each node of ``rbd`` (a nested RBD's nodes in its place),
    and the longest interval of its tasks and tests, 0 with none."""
    for node, curve in curves.items():
        if isinstance(curve, SystemCurve):
            yield from _exact_nodes(curve.rbd, curve.curves)
            continue
        own = rbd._preventive.get(node), rbd._inspection.get(node)
        lengths = [each.interval for each in own if each is not None]
        yield curve, max((x for x in lengths if x < math.inf), default=0.0)


def _event_times(rbd, curves: dict, stop: float, crew=None) -> np.ndarray:
    """The times before ``stop`` at which something happens at an exact time
    to the nodes (or in the ``crew``'s chain), in order, as their ``curves``
    give them: one for each, a nested RBD's nodes' own."""
    own = [curve.atoms(stop).times for curve, _ in _exact_nodes(rbd, curves)]
    if crew is not None:
        own.append(crew.jump_times(stop))
    return np.sort(np.concatenate(own)) if own else np.empty(0)


def _in_the_period(
    rbd, ends: np.ndarray, settle: float, period: float, curves, crew=None
) -> Tuple[np.ndarray, np.ndarray]:
    """How many whole ``period`` have passed from ``settle`` on at each of
    ``ends``, and the time in the first of them that it falls at in its own.
    An end a rounding from an event at an exact time is put before, at or
    after that event of the first period as it is before, at or after the
    event's own time in its period."""
    cycles = np.floor((ends - settle) / period)
    at = settle + np.clip(ends - settle - cycles * period, 0.0, period)
    due = _event_times(rbd, curves, settle + period, crew)
    near = 1e-12 * ends
    first = np.searchsorted(due, at - near)
    count = np.searchsorted(due, at + near) - first
    on = count > 0
    if on.any():
        first, count, end, near = first[on], count[on], ends[on], near[on]
        own = _event_times(rbd, curves, float(end.max()), crew)
        before = np.searchsorted(own, end) - np.searchsorted(own, end - near)
        k = first + np.minimum(before, count)
        after = np.concatenate([[settle], np.nextafter(due, np.inf)])
        at[on] = np.clip(at[on], after[k], np.append(due, np.inf)[k])
    return cycles, at


def _window_counts(
    rbd,
    curves: dict,
    ends,
    working_nodes,
    broken_nodes,
    nodes: bool = False,
    groups: Optional[dict] = None,
    crew=None,
    causes: bool = False,
    down: bool = True,
) -> dict:
    """The system's expected failures and planned outages in ``[0, end)``
    for each of ``ends``, from its nodes' ``curves`` (which count their
    events), and its down time (with ``down``); with ``nodes``, each
    node's expected down time too; with ``causes``, the system failures
    each node causes (its terms of the failures' sum, below, under
    ``"caused"``; with the crews' chain or common-cause groups, each of
    their components' or causes' too, from their rates, #199); and for
    each of ``groups`` (a name and members), the expected number of its
    members' failures and replacements that fall at one instant with
    another's (each stop of a maintenance group is one).
    With limited repair crews (``crew``, a
    ``_chain_transient.CrewSystem``, #162), the ``curves`` are the nested
    RBDs', independent of the crews' chain: the system is worked out
    over the chain at each time, and the chain's own components'
    failures, at their rate in each state, add to its failures.

    The down time (``"down"``) integrates the system's point
    unavailability, worked out as itself and to its own size (#237), as
    ``mission_unavailability`` does. A node's failure takes the system
    down if the node is critical then, which, the nodes being
    independent, it is at ``t`` with probability ``I_B(t)``, its
    Birnbaum importance at the nodes' availabilities then: the system's
    failures are ``integral of sum_i I_B^i(t) dM_i(t)``, ``M_i(t)`` the
    node's expected failures by ``t``, and its planned outages likewise.
    It is summed over the pieces of ``_quadrature``, on each with the
    importance taken as the cubic through its values at the points the
    up time is integrated at (see ``_quadrature.stieltjes``); the events
    at exact times are kept apart and taken together (see
    ``_atom_groups``), and start pieces. The ends do not: a total at
    an end within a piece adds the integral from the piece's start,
    by the same quadrature, so that counting at many times (a nested
    RBD's, for the RBD it is in) costs no more pieces. Past the time the
    nodes have all settled, every count is extended exactly: at its
    long-run rate, or a period at a time.
    """
    ends = np.asarray(ends, dtype=float).ravel()
    horizon = float(ends.max()) if ends.size else 0.0
    # Where the curves are shared (``RepairableRBD._sharing_curves``), so is
    # what is counted over them, to be read at other times.
    memo = rbd._curve_memo if crew is None else None
    held = frozenset(working_nodes), frozenset(broken_nodes)
    asked = (nodes, None if groups is None else tuple(groups), causes, down)
    key = ("counts", horizon, held, asked)
    known, counted = (
        (None, None) if memo is None else memo.get(key, (None,) * 2)
    )
    if (
        known is None
        or known.keys() != curves.keys()
        or any(known[node] is not curve for node, curve in curves.items())
    ):
        counted, for_these = _counted(
            rbd,
            curves,
            ends,
            working_nodes,
            broken_nodes,
            nodes=nodes,
            groups=groups,
            crew=crew,
            causes=causes,
            down=down,
        )
        if memo is not None and not for_these:
            memo[key] = curves, counted
    assert counted is not None
    return counted(ends)


def _counted(
    rbd,
    curves: dict,
    ends: np.ndarray,
    working_nodes,
    broken_nodes,
    *,
    nodes: bool,
    groups: Optional[dict],
    crew,
    causes: bool,
    down: bool,
) -> Tuple[Callable[[np.ndarray], dict], bool]:
    """``_window_counts``' integrals, worked out up to the last of ``ends``,
    as a function of the times to read them at, up to that one; and whether
    it reads them at ``ends`` alone, which it does where they are extended a
    period at a time."""
    from repyability.rbd._curves import _MISSION_POINTS, _settling

    horizon = float(ends.max()) if ends.size else 0.0
    followed = list(curves.values()) + ([crew.curve] if crew else [])
    settle, period = _settling(followed)
    if period is not None and settle + period < horizon:
        # The period the counts are extended by starts (and ends) between
        # two events at exact times, or two times the curves bend at (a
        # test, just after which a new unit may fail at a rate with no
        # bound), so that rounding puts none of them on the wrong side of
        # it.
        past = settle + 1.5 * period
        due = np.concatenate(
            [_event_times(rbd, curves, past, crew)]
            + [curve_breaks(curve, settle, past) for curve in followed]
        )
        due = np.sort(due[due > settle + 1e-9 * period])
        if due.size:
            settle = 0.5 * (settle + float(due[0]))
    reach = min(horizon, settle if period is None else settle + period)
    beyond = ends > reach
    # Each node's events at the times its curve counts them at, and with
    # those at one instant at one time, as the system takes them.
    atoms = {node: curve.atoms(reach) for node, curve in curves.items()}
    instants = _instants(rbd, curves, reach, crew)
    joined = instants.joined(atoms)
    jumps = _atom_groups(
        rbd,
        curves,
        joined,
        instants,
        working_nodes,
        broken_nodes,
        crew,
        causes,
    )
    # The events at exact times start pieces; the ends need not (see
    # ``totals_at``), so that a nested RBD counted at many times costs
    # no more pieces.
    fixed = [jumps.times]
    fixed += [own.times for by in (atoms, joined) for own in by.values()]
    cycles = stop = np.empty(0)
    if period is not None and beyond.any():
        cycles, stop = _in_the_period(
            rbd, ends[beyond], settle, period, curves, crew
        )
        fixed += [np.array([settle]), stop]

    # Each node's events at exact times, kept apart (taken together,
    # below): their running totals, by time.
    exact = {}
    for node, own in atoms.items():
        order = np.argsort(own.times, kind="stable")
        exact[node] = (
            own.times[order],
            _quadrature.running(
                (own.failure + own.arriving)[order], len(order)
            ),
            _quadrature.running(own.planned[order], len(order)),
        )

    def spread(node, events: dict, x: np.ndarray):
        """The node's expected failures and planned outages before
        each time ``x`` (``events``, its curve's there), less those at
        exact times."""
        times, failures, planned = exact[node]
        before = np.searchsorted(times, x, side="left")
        return (
            events["failures"] - failures[before],
            events["planned"] - planned[before],
        )

    # A node whose curve integrates its own downtime (product
    # integration, #685) reports it from there: the integral of the very
    # values read on the pieces below, whose refinement it still sets, as
    # every node's does.
    own_downtime = {
        node: curve.downtime
        for node, curve in curves.items()
        if nodes and integrated(curve)
    }

    def estimate(a: np.ndarray, b: np.ndarray) -> dict:
        x, half = _quadrature.points(a, b)
        failed, importance, fails, rate, own = _critical_at(
            rbd, curves, x, working_nodes, broken_nodes, crew
        )
        out: Dict[Hashable, np.ndarray] = {}
        if down:
            out["down"] = _quadrature.summed(fails, half)
        if nodes:
            for node, values in {**failed, **own}.items():
                out[("downtime", node)] = _quadrature.summed(values, half)
        n = len(a)
        failures, planned = np.zeros(n), np.zeros(n)
        if crew is not None:
            # The chain's components' failures, at their rate in each
            # state, where they take the system down.
            failures += _quadrature.summed(rate, half)
            if causes:
                at_points = {node: 1.0 - q for node, q in failed.items()}
                for key, value in crew.caused(at_points, x, failed).items():
                    out[("caused", key)] = _quadrature.summed(value, half)
        ends_and_points = np.concatenate([a, b, x])
        events = _curves._of_each(
            curves, lambda curve: curve.events(ends_and_points)
        )
        for node in curves:
            counted = spread(node, events[node], ends_and_points)
            for total, values, key in zip(
                (failures, planned), counted, ("caused", None)
            ):
                term = _quadrature.stieltjes(
                    importance[node],
                    values[:n],
                    values[n : 2 * n],  # noqa: E203
                    values[2 * n :],  # noqa: E203
                )
                total += term
                if causes and key is not None:
                    out[(key, node)] = term
        out["failures"], out["planned"] = failures, planned
        return out

    try:
        edges, finest = _quadrature.pieces(
            followed, np.concatenate(fixed), reach, _MISSION_POINTS
        )
        # A node's downtime is refined to its own size, as the counts are
        # (it can be far below the 1 an availability is held to), and the
        # system's however short that takes (as ``mission_unavailability``).
        downtimes = list(curves) + (list(crew.served) if crew else [])
        edges, integrals = _quadrature.refined(
            estimate,
            edges,
            finest,
            _MISSION_POINTS,
            relative={"down"},
            counts={"failures", "planned"}
            | {("downtime", node) for node in downtimes},
        )
    except _quadrature.TooMany as error:
        raise NotImplementedError(
            f"Counting the expected events over [0, {reach}] takes "
            f"{error.count} pieces (the components' curves bend that "
            "often), more than the limit: estimate them by simulation, "
            "with availability() or cost()."
        ) from None
    pieces = len(edges) - 1
    # The events at exact times, at the start of the piece they fall
    # in (each is at an edge).
    starting: Dict[Any, np.ndarray] = {
        "failures": np.zeros(pieces),
        "planned": np.zeros(pieces),
    }
    if causes:
        for node in curves:
            starting[("caused", node)] = np.zeros(pieces)
    if jumps.times.size:
        piece = np.searchsorted(edges, jumps.times, side="right") - 1
        np.add.at(starting["failures"], piece, jumps.failures + jumps.arriving)
        np.add.at(starting["planned"], piece, jumps.planned)
        if causes:
            assert jumps.caused is not None
            for node, values in jumps.caused.items():
                np.add.at(starting[("caused", node)], piece, values)
    for name, members in (groups or {}).items():
        starting[("overlaps", name)] = _overlaps(joined, members, edges)
    keys: List[Any] = ["down"] * down + ["failures", "planned"]
    if causes:
        keys += [("caused", node) for node in curves]
        if crew is not None:
            keys += [("caused", key) for key in crew.cause_keys]
    if nodes:
        keys += [
            ("downtime", node) for node in curves if node not in own_downtime
        ]
        if crew is not None:
            keys += [("downtime", node) for node in crew.served]
    keys += [("overlaps", name) for name in groups or {}]
    series: Dict[Any, np.ndarray] = {
        key: _quadrature.running(
            integrals.get(key, np.zeros(pieces))
            + starting.get(key, np.zeros(pieces)),
            pieces,
        )
        for key in keys
    }

    def totals_at(x: np.ndarray) -> Dict[Any, np.ndarray]:
        """Each series before each time ``x`` (within ``[0, reach]``):
        at an edge, its running total; within a piece, the running
        total at its start, the events there, and its integral from
        there, by the quadrature of the piece's start to ``x``."""
        at = np.minimum(np.searchsorted(edges, x), len(edges) - 1)
        on_edge = edges[at] == x
        out = {key: series[key][at] for key in keys}
        if pieces and not on_edge.all():
            inside = ~on_edge
            k = np.searchsorted(edges, x[inside], side="right") - 1
            k = np.clip(k, 0, pieces - 1)
            partial = _quadrature.in_blocks(estimate, edges[k], x[inside])
            for key in keys:
                out[key][inside] = (
                    series[key][k]
                    + starting.get(key, np.zeros(pieces))[k]
                    + partial.get(key, 0.0)
                )
        return out

    # Past ``reach``: constant rates, or a period at a time.
    rates: dict = {}
    if period is None and beyond.any():
        rates = _settled_rates(
            rbd,
            curves,
            reach,
            horizon,
            working_nodes,
            broken_nodes,
            crew,
        )

    def counts_at(ends: np.ndarray) -> dict:
        beyond = ends > reach
        out: dict = {"downtime": {}, "overlaps": {}, "caused": {}}
        inside = totals_at(ends[~beyond])
        for key, values in series.items():
            totals = np.empty(len(ends))
            totals[~beyond] = inside[key]
            if beyond.any():
                if period is None:
                    rate = rates.get(key, 0.0)
                    totals[beyond] = values[-1] + (ends[beyond] - reach) * rate
                else:
                    base = values[np.searchsorted(edges, settle)]
                    partial = values[np.searchsorted(edges, stop)]
                    totals[beyond] = (
                        base + cycles * (values[-1] - base) + (partial - base)
                    )
            if isinstance(key, tuple):
                out[key[0]][key[1]] = totals
            else:
                out[key] = totals
        for node, downtime in own_downtime.items():
            # At the ends alone: each time off the grid's points costs a sum
            # over them.
            totals = np.empty(len(ends))
            totals[~beyond] = downtime(ends[~beyond])
            if beyond.any():
                if period is None:
                    rate = rates.get(("downtime", node), 0.0)
                    totals[beyond] = (
                        downtime(np.array([reach]))[0]
                        + (ends[beyond] - reach) * rate
                    )
                else:
                    base, whole = downtime(np.array([settle, reach]))
                    totals[beyond] = (
                        base
                        + cycles * (whole - base)
                        + (downtime(stop) - base)
                    )
            out["downtime"][node] = totals
        return out

    return counts_at, bool(cycles.size)


def _settled_rates(
    rbd,
    curves: dict,
    reach,
    horizon,
    working_nodes,
    broken_nodes,
    crew=None,
) -> dict:
    """What ``_window_counts`` counts, per unit time, once every node's
    curve is constant: the system's unavailability, its failures and
    planned outages (each node's rates, from its counts' slope then,
    times its Birnbaum importance), and each node's unavailability;
    with the crews' chain (``crew``), its own components' failures
    too."""
    x = np.array([horizon])
    down = _curves._nodes_down_at(curves, x)
    failures = planned = 0.0
    if crew is not None:
        values = {node: 1.0 - q for node, q in down.items()}
        importance, _, fails, rate, own = crew.evaluate(values, x, down)
        rates: dict = {"down": float(fails[0])}
        failures += float(rate[0])
        for node, value in own.items():
            rates[("downtime", node)] = float(value[0])
        for key, value in crew.caused(values, x, down).items():
            rates[("caused", key)] = float(np.ravel(value)[0])
    else:
        importance, _, fails, _, _ = rbd._importances(
            *_filled_pair(rbd, down, 1, working_nodes, broken_nodes)
        )
        rates = {"down": float(fails[0])}
    span = np.array([reach, reach + max(reach, 1.0)])
    for node, curve in curves.items():
        events = curve.events(span)
        width = span[1] - span[0]
        weight = float(importance[node][0])
        caused = weight * np.diff(events["failures"])[0] / width
        failures += caused
        planned += weight * np.diff(events["planned"])[0] / width
        rates[("downtime", node)] = float(down[node][0])
        rates[("caused", node)] = caused
    rates["failures"], rates["planned"] = failures, planned
    return rates


def _overlaps(atoms: dict, members, edges: np.ndarray) -> np.ndarray:
    """In each piece between ``edges``, the expected number of the
    ``members``' failures and replacements at exact times that fall at
    one instant with another member's: at each such instant the
    members' expected number, less the probability of at least one
    (they are independent). A maintenance group charges one set-up per
    instant."""
    pieces = len(edges) - 1
    own = [atoms[m] for m in members if m in atoms]
    acting = [a.times[(a.failure + a.preventive) > 0.0] for a in own]
    if len(own) < 2 or not any(t.size for t in acting):
        return np.zeros(pieces)
    times = np.unique(np.concatenate(acting))
    expected = np.zeros(len(times))
    none = np.ones(len(times))
    for a in own:
        chance = np.clip(
            _matched(times, a.times, a.failure + a.preventive), 0.0, 1.0
        )
        expected += chance
        none *= 1.0 - chance
    overlap = np.maximum(expected - (1.0 - none), 0.0)
    piece = np.searchsorted(edges, times, side="right") - 1
    keep = (piece >= 0) & (piece < pieces)
    return np.bincount(piece[keep], overlap[keep], pieces)
