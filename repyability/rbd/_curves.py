"""A ``RepairableRBD``'s components over time: each node's availability
curve (a plain unit's renewal curve, block replacement's, a tested
unit's, a standby group's, a nested RBD's, and the repair crews' and
common-cause groups' chains where they couple the components), the
states a run or an analysis starts from, and when the curves settle to
their long run (``_settling``). The values over time (``_windows``) and
the simulations' stand-ins are worked out from these.
"""

import functools
import math
from collections.abc import Mapping
from functools import partial
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.non_repairable import NonRepairable
from repyability.rbd import (
    _ccf_groups,
    _chain_transient,
    _clock_renewal,
    _covariate_schedule,
    _crew_chain,
    _crews,
    _demands,
    _duty,
    _long_run,
    _overrides,
    _partial_maintenance,
    _repairable_capacity,
    _requirements,
    _shutdowns,
    _starts,
    _tied_chain,
    _windows,
    _worn_chain,
)
from repyability.rbd._block_replacement import (
    Begun,
    BlockHead,
    _Duration,
    block_availability,
    plan_availability,
)
from repyability.rbd._common import (
    _cdf_from,
    _cdf_values,
    _common_period,
    _constant_rate,
    _fixed_length,
    _keeps_virtual_age,
    _repair_rate,
    _sf_values,
)
from repyability.rbd._condition_replacement import (
    condition_availability,
    condition_plan_availability,
)
from repyability.rbd._covariate_schedule import scheduled
from repyability.rbd._events import moved_dates
from repyability.rbd._hidden_life import (
    TestedLife,
    TestedLifeCurve,
    TestedLifeSteady,
)
from repyability.rbd._hidden_tests import (
    TestedUnit,
    _Spread,
    kept_starts,
    starts_on,
)
from repyability.rbd._level_replacement import level_model
from repyability.rbd._long_run import (
    _TESTED_CYCLE,
)
from repyability.rbd._measures import density, gained, guaranteed
from repyability.rbd._minimal_repair import (
    MinimalRepairCurve,
    PoissonFailures,
    minimal_curve,
)
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    before_nudge,
    failure_time_scale,
    has_density,
    is_fixed_probability,
    model_mean,
    never_fails,
    reached,
)
from repyability.rbd._point_availability import (
    BackCurve,
    BlockCurve,
    ExponentialCurve,
    First,
    FixedCycleCurve,
    InspectionCurve,
    KeptCurve,
    Later,
    MixedCurve,
    OffLine,
    PartialTestCurve,
    PlanCurve,
    ShiftedCurve,
    StartedBlockCurve,
    SteadyCurve,
    Survival,
    SwitchedCurve,
    SystemCurve,
    TimeChangedCurve,
    failed_at,
)
from repyability.rbd._point_availability import knots as point_knots
from repyability.rbd._point_availability import (
    nearest,
    on_grid,
    on_grids,
    repair_scale,
    settled_within,
    since_block,
    soon_step,
    tabulated,
    unit_curve,
)
from repyability.rbd._sampling import stream_sampler
from repyability.rbd._virtual_age import failure_times
from repyability.rbd.node_state import NodeState
from repyability.rbd.routes import AnalysisRoute
from repyability.utils.checks import structure_method
from repyability.utils.vectors import ROUNDED, WITHIN


def _draws_start(start) -> bool:
    """Whether a component started from ``start`` (a ``NodeState``, or
    None for new) draws what is left of its life, repair or maintenance:
    when it is down, or may be (it may fail to start), up at an age, or up
    with a life of its own (a measured level, or its own model). Up at age
    0 with the node's life, it is new, whatever its ``since_scheduled``
    (or its ``due_in``)."""
    return isinstance(start, NodeState) and (
        _starts.up_chance(start) < 1.0 or start.age > 0 or start.own_life
    )


#: Why a simulation does not start in the long-run state.
_STATIONARY_SIMULATION = (
    "A simulation starts from given states, not from the long-run one: give "
    "each component's NodeState (its age, or how long it has been down). "
    "The exact methods (point_availability, mission_availability, "
    "expected_failures, expected_events, expected_cost, point_capacity and "
    "mission_capacity) take state='stationary'."
)


#: The most nested RBDs the crews' chain is followed over time with: it
#: is solved for each pattern of them up and down.
_MAX_CREW_NESTED = 10


#: How a system's values over time take in its common-cause groups (#158).
_GROUPS_OVER_TIME = (
    " Each common-cause group's members' joint states come from its Markov "
    "chain followed from every member up at 0, or from their states (by "
    "uniformization, or through its tests' first periods, after which they "
    "repeat the long run's; tests and repairs of a general length on pieces "
    "of the time since the test, each at constant rates), and "
    "the system is worked out over the combinations of its members up and "
    "down, the other nodes independent of them; the members' failures by "
    "each cause, at its rate where it takes the system down."
)


#: Grid steps over a component's typical up time, for its point
#: availability (see ``_point_availability``): the error falls as the
#: square of the step, to about 4e-8 here in a mission average.
_POINT_STEPS = 1000
#: And of one put in between two replacements on dates: a value many dates on
#: moves with how often they are by many times what this curve does, and so
#: does its error.
_BETWEEN_DATES_STEPS = 4000
#: Over so much of the middle 80% of a life that is steep at 0, where that is
#: more: a life of which most units fail almost at once and the rest last long
#: (a Weibull's of a shape under 0.4, say) would need millions of steps of its
#: median (see ``_steep_scale``).
_STEEP = 16.0
#: And over the ages at which it may fail, of one replaced at an age soon after
#: a guaranteed life: but no more than so many times as fine, as one that may
#: fail for so short a time has hardly ever failed more than once.
_FAILING_STEPS = 256
_FAILING_FINER = 8
#: And of a cold standby pair with both units repaired at once, whose cycle
#: is worked out less closely than those steps follow it.
_BOTH_STEPS = 500


#: The least of its typical up time that a unit is followed for, however soon
#: the last time asked for: the cube of a far shorter step is no number.
_SOONEST = 1e-60
#: The most grid points for one component's point availability.
_POINT_MAX = 2**22


#: The most pieces ``mission_availability`` integrates over.
_MISSION_POINTS = 5_000_000


def _settling_end(
    curve,
    long_run: Optional[float],
    cycle: float,
    end: float,
    within: Optional[float] = None,
):
    """How far to follow a component's curve that has not settled at its
    long-run unavailability ``long_run`` by ``end`` (see ``_unit_curve``).
    Its distance from that value falls by about the same factor each
    ``cycle`` (an up and a down time), so the largest distances in its
    last two cycles say when it will have settled (``settled_within``, or to
    ``within``): the
    curve is followed until that point is three quarters of the way along,
    as the check wants, and a cycle more. Four times as far where they do
    not say (a distance that does not fall, or too few cycles followed)."""
    grow = 4.0 * end
    if long_run is None or not (
        np.isfinite(cycle) and 0.0 < 2.0 * cycle < end
    ):
        return grow
    t = curve.times
    off = np.abs(curve.down_at(t) - long_run)
    last = t[-1]
    recent = float(off[t > last - cycle].max())
    before = float(off[(t > last - 2.0 * cycle) & (t <= last - cycle)].max())
    if not 0.0 < recent < before:
        return grow
    if within is None:
        within = settled_within(long_run)
    cycles = max(math.log(within / recent) / math.log(recent / before), 0.0)
    settled = last + cycles * cycle
    return min(grow, max(1.25 * end, settled / 0.75 + cycle))


def _up_scale(model, age: Optional[float]) -> float:
    """A typical up time for a unit with lifetime ``model`` (replaced at
    ``age``, if given), to size its point-availability grid by: the smaller
    of its median and the width of its middle 80%; else its typical failure
    time (NaN if it has none, e.g. it never fails)."""
    model = before_nudge(model)
    scale = float("nan")
    qf = getattr(model, "qf", None)
    if qf is not None:
        try:
            with np.errstate(all="ignore"):
                q10, q50, q90 = np.ravel(
                    np.asarray(qf(np.array([0.1, 0.5, 0.9])), dtype=float)
                )
            widths = [w for w in (q50, q90 - q10) if np.isfinite(w) and w > 0]
            if widths:
                scale = min(widths)
        except MODEL_ERRORS:  # a model whose qf cannot take these
            pass
    if not np.isfinite(scale):
        try:
            scale = failure_time_scale(model)
        except MODEL_ERRORS:  # no mean either (e.g. never fails)
            scale = float("nan")
    if age is not None:
        scale = age if not np.isfinite(scale) else min(scale, age)
    return float(scale)


def _steep_scale(model) -> float:
    """The width of the middle 80% of a life that is steep at 0, ever less
    likely to end as it goes on: each tenth of the units takes longer to fail
    than the tenth before it. 0 for any other life. However many of its units
    fail soon after 0, the early grids follow them (see
    ``_point_availability.unit_curve``), and it bends no more sharply later
    than at ages as long."""
    try:
        with np.errstate(all="ignore"):
            tenths = np.ravel(
                np.asarray(
                    before_nudge(model).qf(np.linspace(0.1, 0.9, 9)), float
                )
            )
    except (AttributeError, *MODEL_ERRORS):  # no quantiles
        return 0.0
    if not np.all(np.isfinite(tenths)):  # (Some never fail.)
        return 0.0
    each = np.diff(tenths, prepend=0.0)
    steep = np.all(each[1:] >= each[:-1])
    return float(tenths[-1] - tenths[0]) if steep else 0.0


def _settling(curves) -> Tuple[float, Optional[float]]:
    """When the point availabilities ``curves`` (see
    ``_point_availability``) all settle: the time after which they are
    constant (a period of None) or repeat together with the period returned
    (a time of inf if they never do, as far as is known)."""
    curves = list(curves)
    settle = max((float(curve.settle) for curve in curves), default=0.0)
    periods = {curve.period for curve in curves if curve.period is not None}
    if not periods:
        return settle, None
    try:
        return settle, _common_period(periods)
    except NotImplementedError:  # no common period
        return np.inf, None


#: What a route that simulates such a system by default says of it.
ASKED_FOR = (
    ", as following how far lives and repairs have gone may take a minute "
    "(method='exact' does)"
)


def followed_in_stages(rbd, node) -> bool:
    """Whether a component's values over time come from the chain of a
    group's units in stages (``_standby_stages``), or a nested RBD has such a
    component. These may take a minute, so what simulates by default does so
    of such a system, and works its values out where they are asked for."""
    component = rbd.components[node]
    if isinstance(component, type(rbd)):
        return slow_over_time(component)
    if node not in rbd._standby or not _long_run._standby_by_cycle(rbd, node):
        return False
    try:
        return _long_run._standby_in_stages(rbd, node, over_time=True)
    except NotImplementedError:
        return False


def worn_together(rbd, held: Collection = ()) -> set:
    """The components followed together over time (``_worn_chain``), as they
    share repair crews (but those ``held``), or are tied together, and some of
    them wear."""
    if rbd._crews_couple():
        wear = _crews._wears(rbd, held, over_time=True)
        return {*_crews._crew_served(rbd)}.difference(held) if wear else set()
    if not _ccf_groups._own_chains(rbd):
        return set()
    return {
        member
        for group in rbd._joint_groups
        if _tied_chain.built_here(rbd, group) and _tied_chain.wears(rbd, group)
        for member in group.members
    }


def slow_over_time(rbd, held: Collection = ()) -> bool:
    """Whether the values over time take long to work out: a component but
    those ``held`` is ``followed_in_stages``, or is followed with others
    (``worn_together``)."""
    return bool(worn_together(rbd, held)) or any(
        followed_in_stages(rbd, node)
        for node in rbd.components
        if node not in held
    )


def _node_over_time(rbd, node, kind: str = "availability") -> Tuple[str, str]:
    """How a component's availability over time is found, for ``kind``
    (see ``_over_time``): the route, and a phrase saying how (the
    message it raises, if refused)."""
    from repyability.rbd import routes as r
    from repyability.rbd.repairable_rbd import RepairableRBD

    component = rbd.components[node]
    if isinstance(component, RepairableRBD):
        if (
            kind == "capacity"
            and component._crews_couple()
            and component._has_capacity()
        ):
            return r.REFUSED, str(
                r.refusal(
                    partial(_no_crew_window, component, None, "the capacities")
                )
            )
        inner = _over_time(component, kind=kind)
        if inner.route == r.REFUSED:
            return r.REFUSED, inner.reason
        return inner.route, f"a nested RBD's availability, {inner.route}"
    shelf = r.refusal(partial(_requirements._require_no_shelf, rbd, node))
    if shelf:
        return r.REFUSED, shelf
    for group in rbd._joint_groups:
        if node in group.members and _tied_chain.built_here(rbd, group):
            message = r.refusal(partial(_tied_chain.require, rbd, group))
            if message:
                return r.REFUSED, message
            how = _tied_chain.how(rbd, group)
            return r.NUMERICAL, f"{how}, followed over time"
    if node in rbd._standby:
        message = r.refusal(
            partial(_long_run._require_standby_over_time, rbd, node)
        )
        if message:
            return r.REFUSED, message
        if _long_run._standby_by_cycle(
            rbd, node
        ) and _long_run._standby_in_stages(rbd, node, over_time=True):
            return r.NUMERICAL, _long_run._IN_STAGES
        if (
            _long_run._standby_by_cycle(rbd, node)
            and rbd._standby[node].dormancy_factor != 0.0
        ):
            return (
                r.NUMERICAL,
                "the runs of the units of a warm standby pair with one repair "
                "at a time, as renewal equations on a grid",
            )
        if _long_run._standby_by_cycle(rbd, node):
            return (
                r.NUMERICAL,
                "the regeneration cycle of a cold standby pair with "
                + (
                    "one repair at a time"
                    if _long_run._standby_crews(rbd) == 1
                    else "a crew each"
                )
                + ", as a renewal equation on a grid",
            )
        if rbd._standby[node].key == "markov":
            return (
                r.NUMERICAL,
                "its Markov chain, followed over time by uniformization",
            )
        return (
            r.NUMERICAL,
            "its units' Markov chain, followed over time by " "uniformization",
        )
    if _clock_renewal.on_its_clock(rbd, node):
        why = _clock_renewal.blocker(rbd, node)
        if why is not None:
            return r.REFUSED, str(_clock_renewal.refusal(rbd, node, why))
        return r.NUMERICAL, _clock_renewal.HOW
    if _duty.planned_life(rbd, node) is not None:
        return _time_changed_over_time(rbd, node, kind)
    demands = _demands.demand_times_life(rbd, node)
    if demands is not None:
        why = _demands.over_time_blocker(rbd, node)
        if why is not None:
            return r.REFUSED, _demands.blocked(demands, why)
        return r.EXACT, _demands.HOW
    planned = _demands.planned_demands_life(rbd, node)
    if planned is not None:
        why = _demands.planned_over_time_blocker(rbd, node)
        if why is not None:
            return r.REFUSED, _demands.blocked(planned, why)
        return r.NUMERICAL, _demands.PLANNED_HOW
    message = r.refusal(partial(_requirements._require_time_models, rbd, node))
    if not message:
        message = r.refusal(
            partial(_requirements._require_no_opportunities, rbd, node)
        )
    if not message:
        message = r.refusal(
            partial(_requirements._require_served, rbd, node, over_time=True)
        )
    if not message and node in rbd._imperfect:
        message = r.refusal(
            partial(_requirements._require_minimal_repair, rbd, node)
        )
        if message:
            return r.REFUSED, message
        if rbd._imperfect[node].q < 1.0:
            timed = _requirements._repairs_take_time(component)
            return (
                r.NUMERICAL,
                "Kijima I repairs: its failures a chain in the time it has "
                "run, one step a failure, on a grid"
                + (", each one's repair convolved in" if timed else ""),
            )
        if _requirements._repairs_take_time(component):
            return (
                r.NUMERICAL,
                "minimal repair with repairs that take time: its operating "
                "age followed on a grid, each failure's repair convolved in",
            )
        return (
            r.EXACT,
            "minimal repair in no time: up throughout, failing as often "
            "as its life's cumulative hazard",
        )
    if not message and node in rbd._inspection:
        message = r.refusal(
            partial(
                _requirements._require_tested_exact, rbd, node, window=True
            )
        )
    upgraded = _requirements._upgrade_kind(rbd, node)
    if not message and upgraded is not None:
        message = r.refusal(
            partial(_requirements._require_upgrade_followed, rbd, node)
        )
    schedule = rbd._preventive.get(node)
    calendar = schedule is not None and schedule.policy != "age"
    if not message and calendar:
        message = r.refusal(
            partial(_requirements._require_block_models, rbd, node)
        )
    if message:
        return r.REFUSED, message
    if upgraded == "age":
        return (
            r.NUMERICAL,
            "its renewal equation, solved on a grid up to its upgrade, and "
            "from there with the new life, from the states it may be in "
            "then",
        )
    if upgraded == "kept":
        task = _requirements._kept_task(rbd, node)
        if task == "block replacement":
            return (
                r.NUMERICAL,
                "block replacement followed on a grid from one block time "
                "to the next, the stretch holding its upgrade split there, "
                "each unit with the life in service when it is put in (the "
                "unit in service at its upgrade kept)",
            )
        if task == "tests" and not _requirements._instant_tests_found(
            rbd, node
        ):
            return (
                r.NUMERICAL,
                "its tested unit followed test by test on a grid, and from "
                "the first unit put in from its upgrade on, that unit's "
                "line with the new life for the old (the unit in service at "
                "its upgrade kept)",
            )
        if task == "tests":
            return (
                r.NUMERICAL,
                "its renewals at its tests summed over the test intervals, "
                "each unit with the life in service when it is put in (the "
                "unit in service at its upgrade kept)",
            )
        return (
            r.NUMERICAL,
            "its renewal equation, solved on a grid, each unit with the "
            "life in service when it is put in (the unit in service at its "
            "upgrade kept)",
        )
    if upgraded == "tests":
        if not _requirements._instant_tests_found(rbd, node):
            return (
                r.NUMERICAL,
                "its tested unit followed test by test on a grid up to its "
                "upgrade, and from there a new unit of the new life's, from "
                "each test or repair under way then, on the tests' calendar",
            )
        return (
            r.NUMERICAL,
            "its tests' model up to its upgrade, and from there a new "
            "unit of the new life's, on the tests' calendar",
        )
    if calendar and schedule.level is not None:  # type: ignore
        return (
            r.NUMERICAL,
            "replacement on condition by level: followed from one "
            "inspection to the next on a grid, the units kept by level",
        )
    if calendar and schedule.older_than is not None:  # type: ignore
        return (
            r.NUMERICAL,
            "replacement at a shutdown once older than older_than: "
            "followed from one shut to the next on a grid, the units kept "
            "by age",
        )
    if calendar and schedule.shuts is not None:  # type: ignore
        return (
            r.NUMERICAL,
            "block replacement at the starts of several shutdowns: "
            "followed from one start to the next on a grid, each renewal "
            "taking its own shut's length",
        )
    if calendar and schedule.policy == "condition":  # type: ignore
        return (
            r.NUMERICAL,
            "replacement on condition: followed from one inspection to "
            "the next on a grid, the units kept by age",
        )
    if (
        node in rbd._inspection
        and _requirements._tested_kind(rbd, node) == "unit"
    ):
        return r.NUMERICAL, _TESTED_CYCLE + " over time"
    return r.NUMERICAL, "its renewal equation, solved on a grid"


def _time_changed_over_time(rbd, node, kind: str) -> Tuple[str, str]:
    """How a component on a duty plan that changes over time is found
    over time (see ``_node_over_time``): as its process in operating
    time, seen through its plan (``_duty.time_change_blocker``), else
    refused."""
    from repyability.rbd import routes as r

    route, how = _node_over_time(
        _duty.time_changed_unit(rbd, node), node, kind
    )
    if route == r.REFUSED:
        return route, how
    return route, f"{how}, in operating time, put on the calendar by its plan"


def _over_time(
    rbd,
    reason: str = (
        "Each component's renewal equation solved on a grid, and the "
        "system exactly at its components' availabilities at each time."
    ),
    kind: str = "availability",
) -> "AnalysisRoute":
    """How the availability over time from new is found (see
    ``analysis_routes``), and what is built on it: the method's
    ``reason``. ``kind`` is what is asked: the ``"availability"``, the
    expected events over a ``"window"``, the failures' ``"frequency"``, or
    the ``"capacity"``, which with limited repair crews come from their
    chain (see ``_crew_over_time``)."""
    from repyability.rbd import routes as r

    if kind == "frequency":
        # What counts the failures over a window, where they have a rate.
        window = _over_time(rbd, reason, "window")
        if window.route == r.REFUSED:
            return window
        refusal = r.refusal(partial(_requirements._require_failure_rates, rbd))
        if refusal:
            return r.refused(refusal, _requirements._rate_blockers(rbd))
        return _crew_over_time(rbd, kind) if rbd._crews_couple() else window
    refusal = r.refusal(partial(_shutdowns.require_over_time, rbd))
    if refusal:
        return r.refused(refusal)
    if rbd._crews_couple():
        return _crew_over_time(rbd, kind)
    if rbd._joint_groups:
        refusal = r.refusal(
            partial(
                _ccf_groups._require_groups_over_time,
                rbd,
                {},
            )
        )
        if refusal:
            return r.refused(refusal)
        worn = [_tied_chain.built_here(rbd, g) for g in rbd.ccf_groups]
        if not all(worn):
            reason = reason + _GROUPS_OVER_TIME
        if any(worn):
            reason = (
                reason + " The members of a common-cause group with lives or "
                "repairs that are not exponential are taken jointly, from "
                f"the chain of their states {_crews.WEARING}, followed over "
                "time."
            )
        if rbd._tied_groups:
            reason = (
                reason + _tied_chain.jointly(rbd) + ", followed over time."
            )
    nodes = {node: _node_over_time(rbd, node, kind) for node in rbd.components}
    refusals = {
        n: how for n, (route, how) in nodes.items() if route == r.REFUSED
    }
    if refusals:
        return r.refused(next(iter(refusals.values())), tuple(refusals))
    if _shutdowns.timed(rbd):
        reason = reason + _shutdowns.HELD
    return r.with_nodes(r.NUMERICAL, reason, nodes, "availabilities")


def _crew_over_time(rbd, kind: str) -> "AnalysisRoute":
    """How ``kind`` over time (see ``_over_time``) is found with limited
    repair crews: from their chain, followed over time by
    uniformization (see ``_crew_curve``), unless it refuses."""
    from repyability.rbd import routes as r

    refusal = r.refusal(
        partial(
            functools.partial(_require_crew_over_time, rbd), frozenset(), kind
        )
    )
    if refusal:
        return r.refused(refusal)
    wears = _crews._wears(rbd, over_time=True)
    chain = (
        "The components' states and the repair queue, followed over time "
        f"from the start, {_crews.WEARING}: "
        if wears
        else "The Markov chain of the components' states and the repair "
        "queue, followed over time from its state at 0 by "
        "uniformization: "
    )
    nested = _crew_nested(rbd, frozenset())
    if kind == "window" and nested:
        reason = chain + (
            "the system's expected failures are those of its "
            "components, at their rates in each state, and of each "
            "nested RBD, independent of the chain, at its importance "
            "over the chain and the other nested RBDs' patterns, "
            "integrated by quadrature."
        )
    elif kind == "window":
        reason = chain + (
            "the system's expected failures, and each component's "
            "failures and down time, are the integrals of their rates "
            "over its states."
        )
    elif kind == "frequency":
        reason = chain + (
            "the system's failure frequency is the rate of its components' "
            "failures that take it down, in each state"
            + (
                ", and each nested RBD's own frequency times its importance "
                "over the chain and the other nested RBDs' patterns"
                if nested
                else ""
            )
            + "."
        )
    elif kind == "rate":
        reason = chain + (
            "the system's rate of change is split by the component "
            "whose failure or repair makes each transition (a crew "
            "taking the next job belongs to the repair that freed it), "
            "each part one more vector of the chain"
            + ("" if wears else ", exact")
            + (
                "; a nested RBD's part is its importance over the chain "
                "and the other nested RBDs' patterns times its own rate"
                if nested
                else ""
            )
            + "."
        )
    elif kind == "capacity" and nested:
        reason = chain + (
            "the capacity distribution is the probability of the states "
            "at each level, for each combination of the nested RBDs' "
            "levels, weighted by their own distributions, and over a "
            "mission its integral, by quadrature."
        )
    elif kind == "capacity":
        reason = chain + (
            "the capacity distribution is the probability of the states "
            "at each level, and over a mission its integral."
        )
    elif nested:
        reason = chain + (
            "the system's availability is the probability of the states "
            "it is up in, worked out for each pattern of the nested RBDs "
            "up and down with their own availabilities, and the mission "
            "availability its integral, by quadrature."
        )
    else:
        reason = chain + (
            "the system's availability is the probability of the states "
            "it is up in, and the mission availability its integral"
            + ("." if wears else ", exactly.")
        )
    inner = {"rate": "availability", "frequency": "window"}.get(kind, kind)
    nodes = {node: _node_over_time(rbd, node, inner) for node in nested}
    refusals = {
        n: how for n, (route, how) in nodes.items() if route == r.REFUSED
    }
    if refusals:
        return r.refused(next(iter(refusals.values())), tuple(refusals))
    reason += _crews.left_out(rbd, over_time=True)
    return r.with_nodes(r.NUMERICAL, reason, nodes, "availabilities")


def _require_crew_over_time(
    rbd, forced=frozenset(), kind: str = "availability"
) -> list:
    """Raise what the crews' chain over time refuses, in the order the
    methods check it: what the chain does not cover, of the components
    and their common-cause groups (see ``_require_crew_chain``), and too
    many nested RBDs (see ``_crew_nested``). Return the nested RBDs, less
    those in ``forced``."""
    if kind == "capacity":
        _crews._require_whole_chain(rbd, _crews.EACH_CAPACITY, over_time=True)
    else:
        _crews._require_crew_chain(rbd, over_time=True)
    return _crew_nested(rbd, forced)


def _availability_curves(
    rbd,
    horizon: float,
    skip,
    counts: bool = False,
    stages: bool = False,
    state: Optional[dict] = None,
    groups: bool = False,
) -> dict:
    """Each node's point availability over ``[0, horizon]``, from new,
    as a curve (see ``_point_availability``), except the nodes in
    ``skip`` (held working or failed). With ``counts``, the curves
    count the nodes' expected events too, and follow them until they
    have settled as well; with ``stages``, a degrading component's
    curve follows its stages (see ``_capacity_models``). ``state``
    (checked by ``_states``) starts the nodes it names from their
    states rather than new. With limited repair crews the nodes are not
    independent: their values over time come from the crews' chain
    instead (see ``_crew_curve``). Nor are the members of common-cause
    groups, though each member's own curve is that of a unit alone (at
    its whole failure rate, see ``_requirements._own_failures``):
    ``groups`` says the caller takes them in (see ``_groups_curve``)."""
    assert not rbd._crews_couple(), "the crews' chain, not curves"
    assert groups or not rbd._joint_groups, "the groups' curve, not curves"
    state = state or {}
    curves: dict = {}
    degrading = rbd._capacity_models() if stages else {}
    memo = rbd._curve_memo
    # The curves already built as asked for here (see
    # ``RepairableRBD._keeping_curves``): each stands for building it.
    kept = rbd._curve_keep
    # The units whose curves are built, for their twins (see ``_rests_on``).
    alone: list = []
    for node, component in rbd.components.items():
        if node in skip:
            continue
        start = state.get(node)
        key: Optional[tuple] = (node, float(horizon), stages, start)
        try:
            hash(key)
        except TypeError:  # a nested RBD's own states, as a dict
            key = None
        if memo is not None and key is not None:
            # A curve that counts its events serves one that need not.
            found = memo.get((key, True))
            if found is None and not counts:
                found = memo.get((key, False))
            if found is not None:
                curves[node] = found
                continue
        twin = _curve_twin(rbd, node, start, node in degrading, alone)
        if twin is not None:
            curves[node] = curves[twin]
        else:
            built = None
            if kept is not None and key is not None:
                built = kept.get((key, counts))
            if built is None:
                built = _starting(
                    rbd,
                    node,
                    start,
                    _node_curve(
                        rbd,
                        node,
                        component,
                        horizon,
                        counts,
                        node in degrading,
                        stages,
                        start,
                    ),
                )
            curves[node] = built
            if _rests_on(rbd, node) is not None:
                alone.append((node, start, node in degrading))
        if kept is not None and key is not None:
            kept[(key, counts)] = curves[node]
        if memo is not None and key is not None:
            memo[(key, counts)] = curves[node]
    # A fault tree's events that are not repaired, and so no components,
    # follow curves of their own (see _event_curves.Structured).
    unrepaired = getattr(rbd, "_unrepaired_curves", None)
    if unrepaired is not None:
        curves.update(unrepaired())
    # The nodes a shutdown holds off line, held down inside its windows
    # (see _shutdowns.MaskedCurve).
    return _shutdowns.masked_curves(rbd, curves)


def _kept_for(rbd, changed) -> Optional[dict]:
    """The curves ``rbd`` keeps (see ``RepairableRBD._keeping_curves``)
    that are ``changed``'s too, a diagram rebuilt from ``rbd``'s
    arguments with some of them moved (a lever, see ``_sensitivity``):
    those of the plain units both have under one name with the same life
    and repair models (the very objects), which decide a plain unit's
    curve (see ``_plain_unit``). None if ``rbd`` keeps none.

    ``changed`` keeps them (and what it builds) as its ``_curve_keep``
    for as long as it lives, with nothing to clear them: it must be a
    diagram of the analysis alone, worked out and dropped within
    ``rbd._keeping_curves``, never one handed back to the caller."""
    kept = rbd._curve_keep
    if kept is None:
        return None
    same: Dict[Any, bool] = {}

    def unchanged(node) -> bool:
        if node not in same:
            ours = rbd.components.get(node)
            theirs = changed.components.get(node)
            same[node] = (
                ours is not None
                and theirs is not None
                and _plain_unit(rbd, node)
                and _plain_unit(changed, node)
                and ours.reliability is theirs.reliability
                and ours.time_to_replace is theirs.time_to_replace
            )
        return same[node]

    return {
        (key, counts): curve
        # (As they are now: another thread in an analysis of ``rbd``
        # may keep a curve more meanwhile.)
        for (key, counts), curve in list(kept.items())
        # (A degrading unit's stages are its capacity's too: left out.)
        if not key[2] and unchanged(key[0])
    }


def _plain_unit(rbd, node, maintained: bool = False) -> bool:
    """Whether a component's curve follows from its life and repair
    models alone (and its state at 0): a unit with no schedule, tests,
    imperfect repair or maintenance group, not a nested RBD or a
    standby group, nor on a duty plan that changes over time (its curve
    is its plan's too). Another with the same models has the same
    curve. ``maintained``: but for a schedule or tests of its own."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return not (
        isinstance(rbd.components[node], RepairableRBD)
        or scheduled(rbd.components[node]) is not None
        or _demands.planned_demands_life(rbd, node) is not None
        or node in rbd._standby
        or node in rbd._imperfect
        or node in rbd._member_group
        or not maintained
        and (node in rbd._inspection or node in rbd._preventive)
    )


def _rests_on(rbd, node) -> Optional[tuple]:
    """All that a component's curve follows from but its state at 0 and
    the stages followed: its life and repair models, and its schedule, tests
    and upgrade (each field of them: a new one counts). None for one whose
    curve is its own: tied to others or to a calendar of the site's (a
    maintenance group, a shutdown, opportunities, a duty plan, demands), a
    nested RBD or a standby group, repaired or maintained imperfectly, or
    refused by its name (a shelf of spares)."""
    from repyability.rbd import _shelves

    schedule = rbd._preventive.get(node)
    tests = rbd._inspection.get(node)
    if (
        not _plain_unit(rbd, node, maintained=True)
        or node in rbd._restoring
        or _shelves.held(rbd, node)
        or schedule is not None
        and (
            schedule.policy == "calendar"
            or schedule.shutdown is not None
            or schedule.age_clock is not None
            or schedule.clock is not None
        )
        or tests is not None
        and (tests.shutdown is not None or tests.clock is not None)
    ):
        return None
    component, upgrade = rbd.components[node], rbd._upgrades.get(node)
    return (
        component.reliability,
        component.time_to_replace,
        schedule,
        tests,
        # (Not its cost.)
        None if upgrade is None else (upgrade.at, upgrade.life, upgrade.kept),
    )


def _alike(a, b) -> bool:
    """Whether two parts of what a curve rests on (``_rests_on``) are the
    same: numbers and names that are equal, models that are the same, and
    tuples of these."""
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD

    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(map(_alike, a, b))
    plain = (bool, int, float, str, np.number, type(None))
    if isinstance(a, plain) or isinstance(b, plain):
        return type(a) is type(b) and a == b
    return NonRepairableRBD._same_model(a, b)


def _curve_twin(rbd, node, start, degrading: bool, built: list):
    """A component among ``built`` (each ``(node, start, degrading)``, one
    whose curve is built and rests on nothing of its own, see
    ``_rests_on``) whose curve is ``node``'s: the same models, maintenance
    and tests, the same state at 0 and stages followed alike; or None.
    Identical components (a bank of pumps) then share one curve."""
    own = _rests_on(rbd, node) if built else None
    if own is None:
        return None
    for other, other_start, other_degrading in built:
        if (
            other_degrading == degrading
            and other_start == start
            and _alike(_rests_on(rbd, other), own)
        ):
            return other
    return None


def _of_each(curves: dict, of: Callable) -> dict:
    """``of(curve)`` for each node of ``curves``, worked out once for
    each curve: identical components share one (see ``_curve_twin``),
    and so what is asked of it."""
    found: dict = {}
    out = {}
    for node, curve in curves.items():
        if id(curve) not in found:
            found[id(curve)] = of(curve)
        out[node] = found[id(curve)]
    return out


def _node_curve(
    rbd,
    node,
    component,
    horizon: float,
    counts: bool,
    degrading: bool,
    stages: bool,
    start,
):
    """A node's curve for ``_availability_curves``: a nested RBD's, a
    standby group's, a tested component's or any other unit's."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if isinstance(component, RepairableRBD):
        return _nested_curve(component, horizon, counts, stages, start)
    if start is not None and start.start_probability < 1.0:
        return _called_curve(
            rbd, node, component, horizon, counts, degrading, stages, start
        )
    # (Every kind of unit's curve below: none takes a shelf of spares.)
    _requirements._require_no_shelf(rbd, node)
    if _clock_renewal.on_its_clock(rbd, node):
        return _clock_renewal.clock_curve(rbd, node, horizon, start)
    plan = _duty.planned_life(rbd, node)
    if plan is not None:
        unit = _duty.time_changed_unit(rbd, node)
        # (As far as the operating time by then, and what is due at it. With
        # its counts whatever is asked, as it is read beside its events: see
        # TimeChangedCurve._own.)
        ran = float(plan.operating(horizon)) * (1.0 + 2.0 * ROUNDED)
        inner = _node_curve(
            unit,
            node,
            unit.components[node],
            max(ran, 1e-12 * horizon),
            True,
            degrading,
            stages,
            start,
        )
        return TimeChangedCurve(inner, plan)
    if _demands.demand_times_life(rbd, node) is not None:
        return _demands.demand_curve(rbd, node, start)
    if _demands.planned_demands_life(rbd, node) is not None:
        return _demands.planned_demands_curve(rbd, node, horizon, start)
    if node in rbd._standby:
        if _long_run._standby_by_cycle(rbd, node):
            return _pair_curve(rbd, node, horizon, start)
        return _standby_curve(rbd, node, start)
    if _requirements._upgrade_kind(rbd, node) not in (None, "plan"):
        return _upgraded_curve(rbd, node, horizon, degrading, start)
    if node in rbd._imperfect or node not in rbd._inspection:
        # An imperfectly repaired component's goes through
        # _minimal_repair_curve, which refuses one whose failures are
        # found only by its tests (as _node_over_time does).
        closed = _closed_form_curve(rbd, node, degrading, start)
        if closed is not None:
            return closed
        return _unit_curve(rbd, node, horizon, counts, degrading, start)
    unit = _requirements._tested_unit(rbd, node)
    if unit is not None:
        return _tested_unit_curve(rbd, node, unit, horizon, start)
    steady = start is not None and start.stationary
    life = _requirements._tested_life(rbd, node, np.inf if steady else horizon)
    if life is not None:
        return _tested_life_curve(rbd, node, life, start, horizon)
    rate, interval = _requirements._inspected_rate(rbd, node)
    inspection = rbd._inspection[node]
    if inspection.partial:
        # From new (its state is not taken: see _check_state).
        return PartialTestCurve(
            rate,
            interval,
            inspection.offset,
            inspection.coverage,
            inspection.per_full_test,
        )
    phase = _test_phase(inspection, start)
    if start is None:
        # New at 0, last known up then; first tested at the offset (on a
        # calendar whose last test was interval - offset before 0).
        return InspectionCurve(rate, interval, phase, 0.0)
    if not start.alive:
        raise NotImplementedError(
            f"Component {node!r} has hidden failures, repaired at once "
            "when a test finds them, as the exact values need: it cannot "
            "be down. Give the time since its last test as its "
            "since_scheduled (it was found working), or simulate it: "
            "availability(state=...)."
        )
    # Last known up at its last test, or, put into service since, when
    # it was (at 0, with no since_scheduled: see _test_phase).
    since = phase if start.stationary else _ccf_groups.known_up(start)[1]
    return InspectionCurve(rate, interval, phase, since)


def _starting(rbd, node, start, curve):
    """The unit's ``curve``, which then says how fast it changes just after
    0 (its ``soon``, see ``_rates.soon``) where that is not its own to say,
    and is a life's or a repair's just begun: its failures come at the life's
    density, and those dead on arrival, or down since 0, are back at the
    repair's, but for those that are dead again."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    component = rbd.components[node]
    if (
        hasattr(curve, "soon")
        or isinstance(curve, (ExponentialCurve, SystemCurve, TimeChangedCurve))
        or isinstance(component, RepairableRBD)
        or node in rbd._standby
        or scheduled(component) is not None
    ):
        return curve
    fresh = start is None or (
        not start.stationary
        and start.new
        and not start.own_life
        and start.due_in is None
        and not start.since_scheduled
    )
    down = start is not None and not (
        start.stationary or start.alive or start.down_for or start.own_life
    )
    if not (fresh or down) or (
        start is not None and start.start_probability < 1.0
    ):
        return curve
    life, back = component.reliability, component.time_to_replace
    if down and start.maintenance:
        back = rbd._preventive[node].duration
    dead = float(_cdf_values(life, np.zeros(1))[0])
    if back is None or float(_cdf_values(back, np.zeros(1))[0]) > 0.0:
        return curve  # (Some are back at once.)
    if down:
        curve.soon = lambda t: (1.0 - dead) * density(back, t)
    elif node in rbd._inspection:
        curve.soon = lambda t: -density(life, t)  # (Unseen until a test.)
    else:
        curve.soon = lambda t: (
            dead * (1.0 - dead) * density(back, t) if dead else 0.0
        ) - density(life, t)
    return curve


def _called_curve(
    rbd,
    node,
    component,
    horizon: float,
    counts: bool,
    degrading: bool,
    stages: bool,
    start,
):
    """The curve of a component called on at 0 that may not start (see
    ``_starts``): its curves from the two states it may be in, by their
    chances. One in closed form keeps it (``ExponentialCurve``)."""
    (chance, starts), (missed, fails) = _starts.possible(start)
    options = (horizon, counts, degrading, stages)
    up = _node_curve(rbd, node, component, *options, starts)
    up = _starting(rbd, node, starts, up)
    if isinstance(up, ExponentialCurve):
        return ExponentialCurve(up.life, up.total, chance)
    with _starts.in_one(node, start, fails):
        down = _node_curve(rbd, node, component, *options, fails)
        down = _starting(rbd, node, fails, down)
    return MixedCurve([(chance, up), (missed, down)])


def _closed_form_curve(rbd, node, degrading: bool, start):
    """A component's curve in closed form where it has one (see
    ``_closed_form_rates``: an exponential life and an exponential or
    instant repair, and nothing else; new at 0, or up at any age with
    the node's life, which is the same, a constant rate having no
    memory), with what ``_unit_curve`` refuses refused; else None. Its
    probability of being down and its expected failures are then exact
    at any time: the grid, sized by the typical life and the time asked
    for, does not resolve a repair many times shorter within its first
    steps (1e-5 off at half a step)."""
    if degrading:
        return None
    if start is not None and (
        not start.alive or start.own_life or start.stationary
    ):
        return None
    total = _closed_form_rates(rbd, None, (node,)).get(node)
    if total is None:
        return None
    _requirements._require_time_models(rbd, node)
    _requirements._require_no_opportunities(rbd, node)
    _requirements._require_served(rbd, node, over_time=True)
    life, _ = _closed_form_pair(rbd, node)
    return ExponentialCurve(life, total)


def _test_phase(inspection, start) -> float:
    """How long before 0 a tested component's last test fell, on the
    calendar its state places it: its ``since_scheduled``; with none
    given (new, or a state without one), as from new: first tested at
    its offset, ``interval - offset`` after a test before 0 (0 with no
    offset: first tested after an interval). The simulation's calendar
    (``_event_loop._due``) is the same."""
    since = None if start is None else start.since_scheduled
    if since is not None:
        return float(since)
    offset = inspection.offset
    return float(inspection.interval - offset) if offset else 0.0


def _tested_unit_curve(rbd, node, unit: TestedUnit, horizon: float, start):
    """A tested component's point availability and events from 0 when
    its tests or repairs take time, or its tests can miss a failure of
    a life that is not exponential (see ``_hidden_tests``): new at 0,
    first tested at its offset (or after an interval); in its long-run
    state; up at the age its state gives, known up at its last test (or
    when put into service since); or in a repair, under way for its
    ``down_for``. From a state its tests are on the calendar its phase
    places (``k T - phase``), as the simulation's."""
    inspection = rbd._inspection[node]
    given: tuple
    if start is None or (start.new and start.since_scheduled is None):
        given = (inspection.offset, 0) if inspection.offset else (0.0, 1)
    else:
        phase = _test_phase(inspection, start)
        given = -phase, 1
        if start.stationary:
            given += (("stationary",),)
        elif not start.alive:
            given += (("down", start.down_for),)
        else:
            given += (("alive", *_ccf_groups.known_up(start)),)
    return _followed(unit, horizon, *given)


def _followed(
    unit: TestedUnit, horizon: float, base: float, k0: int, start: Any = None
):
    """``unit``'s curve (see ``TestedUnit.curve``), and how it is followed
    closer (see ``_near_a_guarantee``); ``start`` may be a function of the
    ``setup`` it is on."""

    def curve(unit: TestedUnit, to: float):
        given = start(unit.setup) if callable(start) else start
        return unit.curve(to, base, k0, given)

    out = curve(unit, horizon)
    out.closer = lambda to: curve(unit._finer, to)
    return out


def _tested_life_curve(
    rbd, node, life: TestedLife, start, horizon: float = np.inf
):
    """A tested component's point availability and events from 0, for
    a life other than exponential (see ``_hidden_life``): new at 0
    (first tested at its offset, or after an interval), in its long-run
    state, or at the age its state gives, known up at its last test unless
    it was put into service since. Followed to the ``horizon`` at most."""
    inspection = rbd._inspection[node]
    interval = inspection.interval
    to = partial(TestedLifeCurve, life, horizon=horizon)
    if start is None:
        return to(inspection.offset or interval)
    # Up: its repairs take no time (see _check_state).
    phase = _test_phase(inspection, start)
    if start.stationary:
        return TestedLifeSteady(life, phase)
    first = interval - phase if phase else interval
    if not start.age:
        return to(first)
    model = life.model
    # Last known up at its last test (at 0 with no since_scheduled), at age
    # ``known_age``. Put into service since, it has never been known up.
    since = min(start.age, start.since_scheduled or 0.0)
    known_up, known_down = 1.0, 0.0
    if since < start.age:
        known_age = np.array([start.age - since])
        known_up = float(_sf_values(model.sf, known_age)[0])
        known_down = float(np.atleast_1d(model.ff(known_age))[0])

    def initial(x):
        later = start.age + np.asarray(x, dtype=float)
        return _sf_values(model.sf, later) / known_up

    def initial_down(x):
        later = start.age + np.asarray(x, dtype=float)
        if known_down <= 0.5:
            failed = np.asarray(model.ff(later), dtype=float) - known_down
        else:
            failed = known_up - _sf_values(model.sf, later)
        return np.clip(failed / known_up, 0.0, 1.0)

    def initial_rate(x):
        return density(model, start.age + np.asarray(x, float)) / known_up

    return to(first, initial, initial_down, initial_rate, age=start.age)


def _states(rbd, state, forced=frozenset(), simulated=False) -> dict:
    """``state`` checked (see ``point_availability``): each component it
    names, its ``NodeState``, and each nested RBD, its components'
    states, in the same form; for ``"stationary"``, every component in
    its long-run state. Nodes in ``forced`` (held working or broken)
    take none. ``simulated``: for a simulation, which takes an
    imperfectly repaired component's virtual age (#269)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if state is None:
        return {}
    if isinstance(state, str):
        if state != "stationary":
            raise ValueError(
                "state must be a dict of NodeStates by node, or "
                f"'stationary', got {state!r}."
            )
        return {
            node: (
                _states(component, "stationary")
                if isinstance(component, RepairableRBD)
                else NodeState(stationary=True)
            )
            for node, component in rbd.components.items()
            if node not in forced
        }
    if not isinstance(state, Mapping):
        raise TypeError(
            "state must be a dict of NodeStates by node, or "
            f"'stationary', got {state!r}."
        )
    out: dict = {}
    for node, value in state.items():
        if node not in rbd.components:
            raise _requirements._not_a_component(rbd, node, "state")
        if node in forced:
            raise ValueError(
                f"Node {node!r} is held working or broken: give it no "
                "state."
            )
        component = rbd.components[node]
        if isinstance(component, RepairableRBD):
            if isinstance(value, NodeState):
                if not value.stationary:
                    raise ValueError(
                        f"Node {node!r} is a nested RBD: give its "
                        "components' states, as a dict of NodeStates "
                        "(or 'stationary')."
                    )
                value = "stationary"
            out[node] = _states(component, value, simulated=simulated)
            continue
        if value == "stationary":
            value = NodeState(stationary=True)
        if not isinstance(value, NodeState):
            raise TypeError(
                f"The state of component {node!r} must be a NodeState, "
                f"got {value!r}."
            )
        if _crews._markov(rbd, node):
            _shutdowns.check_state(rbd, node, value)
            out[node] = component._placed(node, value)
            continue
        if value.state is not None:
            raise ValueError(
                f"Component {node!r} is not a MarkovComponent restored by "
                "its own transitions, so it has no state to name (state="
                f"{value.state!r}): give its age, or alive=False if it is "
                "down."
            )
        possible = _starts.possible(value)
        for _, one in possible:
            with _starts.in_one(node, value, one):
                _check_state(rbd, node, one, simulated)
        # (One that is sure not to start is down.)
        out[node] = value if len(possible) > 1 else possible[0][1]
    return out


def only_simulated_from(rbd, node, state) -> bool:
    """Whether only a simulation starts the component from what ``state``
    (the components', see ``_states``) gives it: an age of one repaired
    imperfectly, say."""
    from repyability.rbd import routes as r

    if not isinstance(state, Mapping) or node not in state:
        return False
    return bool(r.refusal(partial(_states, rbd, {node: state[node]})))


def _check_state(rbd, node, state: NodeState, simulated=False) -> None:
    """Raise if a component cannot be in ``state``: a ``since_scheduled``
    off a calendar or past its interval, an age with hidden failures and no
    word of when it was last tested, maintenance it does not have, an age
    it cannot be up at or a repair or maintenance that is always over
    sooner, a virtual age of a component not repaired imperfectly, a planned
    replacement moved that it does not have (a ``due_in``), or a
    state of a kind of component whose state is not taken (an
    imperfectly repaired one's, outside a simulation)."""
    schedule = rbd._preventive.get(node)
    inspection = rbd._inspection.get(node)
    _shutdowns.check_state(rbd, node, state)
    _requirements._check_plan_state(rbd, node, state)
    _requirements._check_moved(rbd, node, state)
    if state.virtual_age is not None and not _keeps_virtual_age(rbd, node):
        raise ValueError(
            f"Component {node!r} is not repaired imperfectly (it has no "
            "'repair') nor restored partly by its maintenance (no "
            "'restoration'), so it has no virtual age: give its age "
            "alone."
        )
    if (
        schedule is not None
        and schedule.level is not None
        and state.alive
        and not state.stationary
    ):
        if state.model is not None:
            raise NotImplementedError(
                f"Component {node!r} is replaced on condition by its "
                "measured degradation level, which its inspections read "
                "from the process of the node: a model of its own is not "
                "followed past them. Give its measured level (level=) "
                "instead."
            )
        if state.level is None and (state.age or state.virtual_age):
            raise ValueError(
                f"Component {node!r} is replaced on condition by its "
                "measured degradation level, which its age does not "
                "give (nor whether its inspections so far kept it): give "
                "the level measured now (level=), with the time since its "
                "last inspection (since_scheduled=)."
            )
    if (
        inspection is not None
        and inspection.partial
        and (state.since_scheduled is not None or not state.new)
    ):
        raise NotImplementedError(
            f"The tests of component {node!r} can miss a failure (a "
            "coverage "
            "below 1): its state (how long since its last full test, "
            "and whether a failure its tests missed is waiting) is not "
            "taken: leave it out (new)."
        )
    interval = None
    if inspection is not None:
        interval = inspection.interval
    elif schedule is not None and schedule.policy not in ("age", "calendar"):
        interval = schedule.interval
    if state.since_scheduled is not None:
        if interval is None:
            raise ValueError(
                f"Component {node!r} is not on a calendar (block "
                "replacement, replacement on condition, or tests): give "
                "it no since_scheduled."
            )
        if state.since_scheduled > interval:
            raise ValueError(
                f"Component {node!r}: since_scheduled, "
                f"{state.since_scheduled:g}, is the time since its last "
                "scheduled replacement or test, at most its interval, "
                f"{interval:g} (the next is then due now)."
            )
        if (
            state.since_scheduled == interval
            and state.alive
            and schedule is not None
            and schedule.level is not None
        ):
            raise ValueError(
                f"Component {node!r} is inspected for its degradation "
                "level, and the level measured now is an inspection's: "
                "give since_scheduled=0 (a unit found at or past the level "
                "it is replaced at, and its replacement begun: "
                "alive=False, maintenance=True)."
            )
    if state.maintenance and (schedule is None or schedule.duration is None):
        raise ValueError(
            f"Component {node!r} has no preventive maintenance that "
            "takes time: it cannot be down for one."
        )
    if state.new or (state.stationary and node in rbd._standby):
        # A standby group in its long-run state starts its units'
        # chain from its long-run distribution.
        return
    if node in rbd._standby:
        raise NotImplementedError(
            f"Component {node!r} is {rbd._standby[node].what}, whose "
            "units' "
            "states are not taken as a state: leave it out (new)."
        )
    restoration = rbd._restoring.get(node)
    if restoration is not None:
        if not simulated:
            raise NotImplementedError(
                f"Component {node!r} is restored only partly by its "
                "maintenance: its state (its age and virtual age) is "
                "taken by the simulations (availability, cost, "
                "simulate_timelines), not here: leave it out (new)."
            )
        if restoration.replace_every is not None and not (
            state.alive and not state.age and not state.virtual_age
        ):
            raise NotImplementedError(
                f"Component {node!r} is replaced at every "
                f"{restoration.replace_every} tasks since it was renewed, "
                "and a state does not say how many it has had since: "
                "leave it out (new), or give no replace_every."
            )
    imperfect = rbd._imperfect.get(node)
    if imperfect is not None:
        if not simulated:
            raise NotImplementedError(
                f"Component {node!r} is repaired imperfectly: its state "
                "(its age and virtual age) is taken by the simulations "
                "(availability, cost, simulate_timelines), not here: "
                "leave it out (new)."
            )
        if imperfect.process is not None and (
            state.virtual_age is not None or state.own_life
        ):
            raise NotImplementedError(
                f"Component {node!r} is repaired by its fitted "
                f"{imperfect.process.kind} model's own rule, whose state "
                "after a failure is not a Kijima virtual age: give its "
                "age alone (the time it has run since new without a "
                "failure), or leave it out (new)."
            )
        if (
            imperfect.replace_after is not None
            or schedule is not None
            or inspection is not None
        ):
            raise NotImplementedError(
                f"Component {node!r} is repaired imperfectly and "
                "replaced after some failures, maintained or tested, "
                "which would need its failures or operating time "
                "since it was renewed, which a state does not give: "
                "leave it out (new)."
            )
    component = rbd.components[node]
    if scheduled(component) is not None:
        _covariate_schedule.check_state(
            rbd, node, state, inspection is not None
        )
        if state.alive:
            return
    life = component.reliability
    if state.own_life:
        life = _check_own_life(rbd, node, state, simulated)
    if state.stationary or (
        state.alive
        and not state.age
        and not state.virtual_age
        and not state.own_life
    ):
        return
    for what, model in [
        ("reliability", life),
        ("repairability", component.time_to_replace),
    ]:
        if is_fixed_probability(model):
            raise NotImplementedError(
                f"Component {node!r}: its {what} model is a probability, "
                "not a distribution of times, so it cannot start part "
                "way through a life or repair: leave it out (new)"
                + (
                    ", or give its spec a demand_rate, which makes its "
                    "failures a life."
                    if what == "reliability"
                    else "."
                )
            )
    if state.alive:
        # A unit with hidden failures was known to be up only at its
        # last test, or when put into service since.
        since = 0.0
        if inspection is not None:
            if state.since_scheduled is None:
                raise ValueError(
                    f"Component {node!r} is tested for hidden failures, so "
                    f"at age {state.age:g} it may have failed unseen since "
                    "its last test, and its state does not say when that "
                    "was: give since_scheduled, the time since then (0 if "
                    "it is known to be working now)."
                )
            since = min(state.age, state.since_scheduled)
        age = state.age - since + (state.virtual_age or 0.0)
        if state.own_life:
            # Its own life, at its age within it (from now: 0).
            own, at = _overrides.life_now(node, component, state)
            life, age = own, 0.0 if at is None else at
        try:
            survive = _sf_values(life.sf, np.array([age]))
        except NotImplementedError as error:
            raise NotImplementedError(
                f"Component {node!r} is up at age {age:g}, and what is left "
                "of such a life is not worked out: leave it out (new). "
                f"{error}"
            ) from None
        if not reached(survive):
            raise ValueError(
                f"Component {node!r} cannot be up at age {age:g}: its "
                f"reliability there is {survive[0]:.3g}."
            )
        return
    _crews.check_state(rbd, node, state)
    model = (
        schedule.duration  # type: ignore[union-attr]
        if state.maintenance
        else component.time_to_replace
    )
    left = _sf_values(model.sf, np.array([state.down_for]))
    if not reached(left):
        raise ValueError(
            f"Component {node!r} cannot have been down for "
            f"{state.down_for:g}: its "
            f"{'maintenance' if state.maintenance else 'repair'} is "
            "always over by then."
        )


def _check_own_life(rbd, node, state: NodeState, simulated: bool):
    """Raise if component ``node`` cannot start with a life of its own
    (``state.level`` or ``state.model``, see ``_overrides``): its own
    model must be one the component could have been given, and its level
    one of the life it is of; and the unit must be one whose first life
    the analyses follow by itself (a plain unit, or one on age or block
    replacement), not one tested for hidden failures, repaired
    imperfectly, run part of the time, in a standby or common-cause
    group, replaced on condition, or (outside a simulation) in a repair
    crews' Markov chain, each of which starts its units its own way.
    Return the life of the unit in service now."""
    from repyability.rbd.non_repairable_rbd import _check_joint_state

    life = _overrides.unit_life(node, rbd.components[node], state)
    # A joint model's unit is at its prediction's age.
    _check_joint_state(node, life, state)
    what = None
    schedule = rbd._preventive.get(node)
    spec = getattr(rbd, "_init_args", {}).get("components", {}).get(node)
    if node in rbd._inspection:
        what = "is tested for hidden failures"
    elif node in rbd._imperfect:
        what = "is repaired imperfectly"
    elif node in rbd._restoring:
        what = "is restored partly by its maintenance"
    elif node in rbd._standby:
        what = "is " + rbd._standby[node].what
    elif isinstance(spec, dict) and spec.get("duty") is not None:
        what = "operates part of the time (a duty)"
    elif any(node in group.members for group in rbd.ccf_groups):
        what = "is in a common-cause group"
    elif _tied_chain.group_of(rbd, node) is not None:
        what = "is tied to others by dependencies"
    elif (
        schedule is not None
        and schedule.policy == "condition"
        and (schedule.level is None or state.model is not None)
    ):
        what = "is replaced on condition"
    elif (
        not simulated
        and _crews._crews_limited(rbd)
        and node in _crews._crew_served(rbd)
    ):
        what = (
            "shares limited repair crews, whose Markov chain takes "
            "exponential lives"
        )
    if what is not None:
        raise NotImplementedError(
            f"Component {node!r} {what}: starting it with a life of its "
            "own (a measured level, or its own model) is not worked out "
            "yet. Give its state without it, or leave it out (new)."
            + (
                " Or simulate it: availability(state=...)."
                if "crews" in what
                else ""
            )
        )
    return life


def _simulation_states(rbd, state, forced=frozenset()) -> dict:
    """``state`` checked for a simulation (see ``availability``): as
    ``_states`` checks it, none stationary (a simulation starts from
    given states), and see ``_check_simulated``."""
    if state is None:
        return {}
    states = _states(rbd, state, forced, simulated=True)
    _check_simulated(rbd, states)
    return states


def _check_simulated(rbd, states: dict) -> None:
    """Raise if a simulation cannot start from ``states`` (checked by
    ``_states``): a component in its long-run state, which only the
    exact methods take; one started from a state whose draws are not
    streamed, being its own subclass or having a model other than a
    surpyval parametric one; or more components down in a repair or
    maintenance going on than repair crews to work on them."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    served = (
        set(_crews._crew_served(rbd)) if _crews._crews_limited(rbd) else set()
    )
    for node, start in states.items():
        component = rbd.components[node]
        if isinstance(component, RepairableRBD):
            _check_simulated(component, start)
            continue
        if start.stationary:
            raise NotImplementedError(
                f"Component {node!r} is given its long-run state. "
                f"{_STATIONARY_SIMULATION}"
            )
        if start.new or _crews._markov(rbd, node):
            continue
        if (
            type(component) is not NonRepairable
            or (
                stream_sampler(component.reliability) is None
                and scheduled(component) is None
            )
            or stream_sampler(component.time_to_replace) is None
        ):
            raise NotImplementedError(
                f"Component {node!r} draws its events its own way (it is "
                f"a {type(component).__name__}, or its models are not "
                "surpyval parametric ones), so it cannot start part way "
                "through a life or repair: leave it out (new)."
            )
        if start.own_life and start.model is not None:
            life, at = _overrides.life_now(node, component, start)
            if at is not None and stream_sampler(life) is None:
                raise NotImplementedError(
                    f"Component {node!r}: its own model draws its events "
                    "its own way (it is not a surpyval parametric one), so "
                    "a simulation cannot draw what is left of its life: "
                    "give a surpyval parametric model."
                )
    if served:
        # (A repair that waits out its own delay first holds no crew yet.)
        _starts.require_crews(
            [
                start
                for node, start in states.items()
                if node in served
                and (start.maintenance or not _crews._delays_crews(rbd, node))
            ],
            rbd.repair_crews,
        )


def _curves_at(
    rbd, curves: dict, x: np.ndarray, working_nodes, broken_nodes, method
) -> np.ndarray:
    """The system's point availability at the times ``x``, from its
    nodes' curves (the forced nodes held at 1 or 0)."""
    probabilities = _of_each(curves, lambda curve: curve.at(x))
    for node in list(rbd.in_or_out) + list(working_nodes | broken_nodes):
        probabilities[node] = np.ones(len(x))
    probabilities = rbd._probabilities_with_overrides(
        probabilities, working_nodes, broken_nodes
    )
    return np.asarray(
        rbd.system_probability(probabilities, method=method), dtype=float
    )


def _curves_down_at(
    rbd, curves: dict, x: np.ndarray, working_nodes, broken_nodes
) -> np.ndarray:
    """The system's point unavailability at the times ``x``, from its
    nodes' curves (the forced nodes held at 1 or 0): the system's
    failing at the nodes' own probabilities of being down, each worked
    out in its own right, so that a small value keeps its precision
    (#237)."""
    return _system_down(
        rbd, _nodes_down_at(curves, x), len(x), working_nodes, broken_nodes
    )


def _system_down(
    rbd, failures: dict, size: int, working_nodes, broken_nodes
) -> np.ndarray:
    """The system's probability of being down at ``size`` times, its
    nodes down with the probabilities ``failures`` then (the forced nodes
    held at 0 or 1)."""
    down = rbd._system_unreliability(
        *_windows._filled_pair(
            rbd, failures, size, working_nodes, broken_nodes
        )
    )
    return np.clip(np.asarray(down, dtype=float), 0.0, 1.0)


def _nodes_down_at(curves: dict, x: np.ndarray) -> dict:
    """Each node's probability of being down at the times ``x``, from its
    curve, which works it out in its own right (#237)."""
    return _of_each(curves, lambda curve: curve.down_at(x))


def _closed_form_pair(rbd, node) -> Tuple[float, float]:
    """A component's failure rate and the sum of its failure and
    repair rates (``inf`` for an instant repair), or ``(nan, nan)``
    where they are not constant."""
    component = rbd.components.get(node)
    if type(component) is not NonRepairable:
        return math.nan, math.nan
    life = _constant_rate(component.reliability)
    repair = _repair_rate(component.time_to_replace)
    if life is None or repair is None:
        return math.nan, math.nan
    return life, life + repair


def _closed_form_rates(rbd, states, nodes=None) -> Dict[Hashable, float]:
    """Of ``nodes`` (by default every component), those whose
    probability of being down over time has a closed form (an
    exponential life, an exponential or instant repair and nothing
    else, see ``_point_availability.ExponentialCurve``), with the rate it
    settles at: the sum of their failure and repair rates (``inf`` for an
    instant repair)."""
    out: Dict[Hashable, float] = {}
    for node in rbd.components if nodes is None else nodes:
        if (
            (states or {}).get(node) is not None
            or node in rbd._preventive
            or node in rbd._inspection
            or node in rbd._imperfect
            or node in rbd._standby
        ):
            continue
        life, total = _closed_form_pair(rbd, node)
        if not math.isnan(total):
            out[node] = total
    return out


def _uniformized(what: str, generator, start, steady, vectors):
    """A Markov chain followed over time from ``start`` (see
    ``_chain_transient.followed``), or a NotImplementedError saying
    whose (``what``) cannot be."""
    try:
        return _chain_transient.followed(generator, start, steady, vectors)
    except NotImplementedError as error:
        raise NotImplementedError(
            f"{what} Markov chain cannot be followed over time here: "
            f"{error}. Simulate it with availability()."
        ) from None


def _crew_followed(chain, start, columns: Sequence[Any]):
    """The crews' ``chain`` over time from a ``start`` (``_crew_start``),
    with what its states and its transitions count for (``columns``, each an
    array of a value a state, or ``CrewChain.counted``)."""
    if chain.worn is not None:
        return _worn_chain.Columns(start, columns)
    return _uniformized(
        "The repair crews'",
        chain.generator,
        start,
        chain.probabilities,
        np.column_stack(columns),
    )


def _steps_to(end: float, step: float) -> int:
    """The number of steps of ``step`` that reach ``end``: the last point is
    never the rounding of ``end / step`` before it, where the curve would be
    taken at its long run already."""
    n = int(np.ceil(end / step))
    return n if n * step >= end else n + 1


def _pair_curve(rbd, node, horizon: float, start: Optional[NodeState] = None):
    """A standby group of lives or repairs that are not exponential over
    ``[0, horizon]`` from new: in stages (``_standby_stages``), but for a
    pair with a way of its own: a cold one (see ``_standby_cycle.over_time``,
    and
    ``_standby_both_cycle`` with both units repaired at once): on a grid of
    ``_POINT_STEPS`` steps (``_BOTH_STEPS`` with both repaired at once)
    over a typical life, only as long as it takes to settle at its
    long-run values, which the curve holds after; or, for a ``start``
    that is stationary, in its long-run state throughout."""
    from repyability.rbd import (
        _standby_both_cycle,
        _standby_chain,
        _standby_cycle,
        _standby_stages,
    )

    in_stages = _long_run._standby_in_stages(rbd, node, over_time=True)
    component = rbd.components[node]
    life = component.reliability
    repair = _long_run._group_repair(rbd, node)
    if start is not None and start.stationary:
        return _standby_cycle.steady(_long_run._standby_long_run(rbd, node))
    if in_stages:
        return _standby_stages.over_time(
            _standby_stages.group_of(rbd, node), max(horizon, 0.0)
        )
    if rbd._standby[node].dormancy_factor != 0.0:
        return _warm_pair_curve(rbd, node, max(horizon, 0.0))
    scale = _up_scale(life, None)
    alone = _long_run._standby_crews(rbd) == 1  # one repair at a time
    horizon = max(horizon, 0.0)
    step = horizon / 1024.0 if horizon > 0.0 else np.inf
    if np.isfinite(scale):
        step = min(step, scale / (_POINT_STEPS if alone else _BOTH_STEPS))
    if not np.isfinite(step):
        step = 1.0
    if not has_density(repair) and model_mean(repair) > 0.0:
        # The curve bends at a fixed repair time: on the grid, or on the finer
        # ones near 0.
        fixed = model_mean(repair)
        step = (
            on_grid(step, fixed)
            if step <= fixed
            else fixed * 2.0 ** math.floor(math.log2(step / fixed))
        )
    switching = rbd._standby[node].switching_probability
    values: Optional[_standby_chain.StandbyLongRun]
    if alone:
        pair = _standby_cycle.Pair(life, repair, switching)
        values = _long_run._standby_long_run(rbd, node)
    else:
        # A little past its end, and the same for horizons near each other.
        reach = max(horizon, 16.0 * step) + 2.0 * step
        reach = step * 2.0 ** math.ceil(math.log2(reach / step))
        if np.isfinite(scale):
            reach = scale * 2.0 ** math.ceil(math.log2(reach / scale))
        pair = _standby_both_cycle.BothPair(
            life,
            repair,
            switching,
            _new_unit_curve(life, repair, reach),
            reach,
        )
        values = pair.long_run()
    end = max(horizon, 16.0 * step)
    cycle = np.inf
    if values is not None and values.unit_failure_frequency > 0.0:
        cycle = 1.0 / values.unit_failure_frequency
        end = min(end, max(8.0 * cycle, 16.0 * step))
    while True:
        n = _steps_to(end, step)
        if 2 * n > _POINT_MAX:
            raise NotImplementedError(
                f"Component {node!r} would need more than {_POINT_MAX} "
                f"grid points to follow its availability to {end} (its "
                f"typical life is about {scale:.3g}): estimate it by "
                "simulation, with availability()."
            )
        curve = _standby_cycle.followed(pair, step, n)
        if end >= horizon or values is None or curve.settled(values):
            break
        end = min(
            horizon,
            _settling_end(
                curve,
                values.unavailability,
                cycle,
                end,
                curve.within(values.unavailability),
            ),
        )
    curve.long_run = values
    _standby_cycle.follow_early(curve)
    return curve


def _warm_pair_curve(rbd, node, horizon: float):
    """A warm standby pair over ``[0, horizon]`` from new, one repair at a
    time (see ``_standby_warm_window``) or both units repaired at once (see
    ``_standby_warm_both_window``)."""
    from repyability.rbd import _standby_warm_both_window as _both
    from repyability.rbd import _standby_warm_window as _window

    component = rbd.components[node]
    life = component.reliability
    repair = _long_run._group_repair(rbd, node)
    dormancy = rbd._standby[node].dormancy_factor
    scale = _up_scale(life, None)
    # The same for horizons near each other.
    reach = scale * 2.0 ** math.ceil(math.log2(max(horizon / scale, 1e-6)))
    failed = First(down_sf=_taking(repair), down_splits=point_knots(repair))

    def alone(lives, first=None):
        return _new_unit_curve(lives, repair, reach, first=first)

    slower = _window.Slower(life, dormancy)
    pair: _window.WarmPair
    if _long_run._standby_crews(rbd) == 1:
        pair = _window.WarmPair(life, repair, dormancy, alone(slower, failed))
    else:
        others = [
            alone(lives, first)
            for lives in (slower, life)
            for first in (failed, None)
        ]
        pair = _both.WarmBothPair(life, repair, dormancy, others)
    return pair.curve(reach)


def _standby_curve(rbd, node, start: Optional[NodeState] = None):
    """A standby group over time (see ``_chain_transient.ChainCurve``):
    its units' Markov chain from every unit ready (a Markov component's
    from its own start, or the state ``start`` names), or, for a
    ``start`` that is stationary, from its long-run distribution."""
    arrangement = rbd._standby[node]
    component = rbd.components[node]
    if isinstance(component, _tied_chain.Member):
        followed = component.followed()
        if followed is not None:
            return _chain_transient.ChainCurve(followed)
    group = _long_run._group_chain(rbd, node)
    if start is not None and start.stationary:
        initial = group.probabilities
    elif arrangement.key == "markov":
        # From the start it was given, or the state it is in.
        initial = rbd.components[node]._starting(start)
    else:
        initial = np.zeros(len(group.states))
        initial[0] = 1.0
    chain = _uniformized(
        f"Component {node!r} is {arrangement.what}, whose",
        group.generator,
        initial,
        group.probabilities,
        np.column_stack(
            [group.up, group.failures, group.unit_failures, 1.0 - group.up]
            + [
                # Whether it is in each state it works in, for the
                # capacity it has there.
                (np.arange(len(group.up)) == i).astype(float)
                for i in np.flatnonzero(group.up)
                if arrangement.key == "markov"
                and rbd.components[node].capacity is not None
            ]
        ),
    )
    return _chain_transient.ChainCurve(chain)


def _nested_curve(
    rbd,
    horizon: float,
    counts: bool = False,
    stages: bool = False,
    start=None,
):
    """This RBD as a node of another, over time: the structure function
    at its own nodes' curves (a ``SystemCurve``), or, with limited
    repair crews, its crews' chain (see ``_crew_curve``). ``counts``,
    ``stages`` and ``start`` are as for ``_availability_curves``."""
    if rbd._joint_groups and not rbd._crews_couple():
        return _ccf_groups._groups_curve(
            rbd, horizon, states=start or {}, counts=counts, stages=stages
        )
    if not rbd._crews_couple():
        inner = _availability_curves(
            rbd, horizon, set(), counts, stages, start
        )
        return SystemCurve(rbd, inner, *_settling(inner.values()))
    curve = _crew_curve(rbd, horizon, states=start or {}, counts=counts)
    if stages and rbd._has_capacity():
        curve.capacity = _repairable_capacity._crew_capacity_over(
            rbd, horizon, set(), set(), start or {}
        )
    return curve


def _crew_nested(rbd, forced) -> list:
    """The nodes the crews' chain is followed over time beside, each
    independent of it, as a pattern up or down: the nested RBDs (with
    crews of their own) and the Markov components (restored by their own
    transitions, see ``_crews._crew_served``), those not held working or
    broken. Raise if there are too many."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    nested = [
        node
        for node, component in rbd.components.items()
        if (isinstance(component, RepairableRBD) or _crews._markov(rbd, node))
        and node not in forced
    ]
    if len(nested) > _MAX_CREW_NESTED:
        raise NotImplementedError(
            f"With limited repair crews, the availability over time is "
            "worked out for each pattern of the nested RBDs and Markov "
            f"components up and down: {len(nested)} are more than the "
            f"{_MAX_CREW_NESTED} it takes. Simulate it with "
            "availability()."
        )
    return nested


def _beside_crews(
    rbd, node, horizon: float, counts=False, start=None, stages=False
):
    """The curve of a node beside the crews' chain (``_crew_nested``):
    a nested RBD's, or a Markov component's own chain (with its
    ``stages``, its capacity's, as ``_availability_curves``'s)."""
    return _node_curve(
        rbd, node, rbd.components[node], horizon, counts, False, stages, start
    )


def _crew_vectors(
    rbd, chain, values: dict, working_nodes, broken_nodes, method: str
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Over the states of the crews' ``chain``, with the other nodes'
    probabilities ``values`` (arrays, one entry per state): whether the
    system is up, whether it is down, and each node's Birnbaum
    importance (with, under ``_STRIKES``, whether each transition is a
    strike of a common-cause group's shared causes that fails the system,
    see ``_crew_strikes``)."""
    size = len(chain.probabilities)
    own = {
        node: chain.up[:, k].astype(float)
        for k, node in enumerate(chain.nodes)
    }
    own.update(values)
    filled = _windows._filled(rbd, own, size, working_nodes, broken_nodes)
    importance, works, fails, _, _ = rbd._importances(filled)
    up = works if structure_method(method) == "p" else 1.0 - fails
    importance = {**importance, _STRIKES: _crew_strikes(rbd, chain, filled)}
    return (
        np.asarray(up, dtype=float),
        np.asarray(fails, dtype=float),
        importance,
    )


class _Strikes:
    """The key of the shared causes' part among a chain's importances
    (equal to no node name)."""


_STRIKES = _Strikes()


def _crew_strikes(rbd, chain, filled: dict) -> np.ndarray:
    """Whether each transition of the crews' ``chain`` (rows) is a strike of
    a common-cause group's (columns) shared causes that fails the system
    (#251), the nodes up with the probabilities ``filled`` in the state it is
    from: it takes the system down where it is up, and down with the members
    that the cause strikes down (as ``_ccf_groups._ccf_outage_terms`` has
    it)."""
    sources, _, _, whose = chain.transitions
    own = len(chain.nodes)
    out = np.zeros((len(sources), len(rbd.ccf_groups)))
    if not rbd.ccf_groups:
        return out
    now = rbd._system_probabilities(filled)
    zero = np.zeros(len(chain.probabilities))
    for cause, struck in enumerate(chain.causes):
        at = np.flatnonzero((chain.strikes == cause) & (whose >= own))
        if at.size:
            hit = {**filled, **{chain.nodes[k]: zero for k in struck}}
            fails = gained(now, rbd._system_probabilities(hit))
            out[at, whose[at] - own] = fails[sources[at]]
    return out


def _crew_fails(rbd, chain, importance: dict) -> np.ndarray:
    """Whether each transition of the crews' ``chain`` (rows) fails the
    system, in the column of whose it is (#199, ``_cause_keys``): a
    component's own failure takes it down where the component is critical
    (its Birnbaum ``importance``, 1 or 0, in the state it is from), as
    ``system_failure_frequency`` has it; then a common-cause group's shared
    causes' strikes (see ``_crew_strikes``)."""
    sources, alone = chain.transitions[0], chain.fails_alone()
    own = [
        alone[:, i] * importance[node][sources]
        for i, node in enumerate(chain.nodes)
    ]
    return np.column_stack([*own, importance[_STRIKES]])


def _crew_failing_each(rbd, chain, importance: dict) -> Any:
    """What ``_crew_fails``, as the chain is followed over time with it: the
    system's failures by each of the chain's components, and then by each
    common-cause group's shared causes."""
    return chain.counted(_crew_fails(rbd, chain, importance))


def _crew_failing(rbd, chain, importance: dict) -> Any:
    """The same of the system's failures by any of them."""
    return chain.counted(_crew_fails(rbd, chain, importance).sum(axis=1))


def _cause_keys(rbd, chain) -> list:
    """Whose the columns of ``_crew_failing_each`` are: the chain's
    components, then each common-cause group, as the tuple of its
    members."""
    return list(chain.nodes) + [
        tuple(group.members) for group in rbd.ccf_groups
    ]


def _crew_each(rbd, chain, nested: list, working, broken, method: str) -> list:
    """For each pattern of the ``nested`` RBDs up and down, the rate of
    the system's failures by each of the crews' chain's components in
    each state (see ``_crew_failing_each``), for ``CrewSystem``'s
    ``causes``."""
    size = len(chain.probabilities)
    out = []
    for pattern in range(2 ** len(nested)):
        _, _, importance = _crew_vectors(
            rbd,
            chain,
            {
                node: np.full(size, float((pattern >> j) & 1))
                for j, node in enumerate(nested)
            },
            working,
            broken,
            method,
        )
        out.append(_crew_failing_each(rbd, chain, importance))
    return out


def _never_together(nodes: list) -> NoReturn:
    """Raise that the crews' chain does not come to the ``nodes`` down
    together."""
    raise NotImplementedError(
        f"Components {nodes} start down together, which the repair crews' "
        "Markov chain never comes to: a dependency has one of them stand "
        "still while another is down. Start one of them up, or simulate with "
        "availability()."
    )


def _crew_start(rbd, chain, states: dict) -> Any:
    """Where the crews' chain is at 0, from the components' ``states``
    (checked by ``_states``), for ``_crew_followed``: the probabilities of
    its states, or, where its components wear, them as they are followed
    from then (``_worn_chain.started``). Every component is up
    (a component's age does not matter, where its life is exponential),
    each in its long-run state (all of them, ``"stationary"``), or as
    they say: a component down is in a repair (as its repair is
    exponential, however long it has taken), one that may fail to start is
    by its chance (see ``_starts``), and none waits, so there can be no
    more down than crews."""
    named = {node: states[node] for node in chain.nodes if node in states}
    if chain.worn is None:
        _overrides.refuse_in_chain(named)
    stationary = [node for node, s in named.items() if s.stationary]
    if stationary:
        if len(stationary) < len(chain.nodes):
            raise NotImplementedError(
                "With limited repair crews, the components' long-run "
                "states are tied together by the repair queue: start "
                "every component in its long-run state "
                "(state='stationary'), or give each its state."
            )
        if chain.worn is not None:
            return chain.worn.late
        return np.array(chain.probabilities, dtype=float)
    assert rbd.repair_crews is not None  # limited crews only
    _starts.require_crews(named.values(), rbd.repair_crews)
    if chain.worn is not None:
        try:
            return _worn_chain.started(rbd, chain, named)
        except KeyError:
            _never_together(
                [node for node in named if _starts.up_chance(named[node]) < 1]
            )
    place = {
        (*state, phases): k
        for k, (state, phases) in enumerate(zip(chain.states, chain.phases))
    }
    # (With a delay, a repair's crew is called to it at 0.)
    repairs = [
        _crew_chain.as_job(repair)
        for repair in _crews._chain_repairs(
            rbd, chain.nodes, _crews._crew_chain_rates(rbd)
        )
    ]
    start = np.zeros(len(chain.probabilities))
    for chance, down in _starts.joint([named.get(n) for n in chain.nodes]):
        phases = tuple(
            repair.begun if k in down else 0
            for k, repair in enumerate(repairs)
        )
        if (down, (), phases) not in place:
            _never_together([chain.nodes[i] for i in down])
        start[place[down, (), phases]] = chance
    return start


def _crew_curve(
    rbd,
    horizon: float,
    working_nodes=frozenset(),
    broken_nodes=frozenset(),
    method: str = "p",
    states: Optional[dict] = None,
    counts: bool = False,
) -> "_chain_transient.CrewCurve":
    """The system over time with limited repair crews (see
    ``_chain_transient.CrewCurve``): the crews' chain, without the
    nodes held working or broken, from the components' ``states``
    (see ``_crew_start``), with the nested RBDs' own curves (each from
    its own state in ``states``) to ``horizon``, counting their events
    with ``counts``."""
    states = states or {}
    working, broken = set(working_nodes), set(broken_nodes)
    forced = working | broken
    nested = _require_crew_over_time(rbd, frozenset(forced))
    chain = _crews._crew_chain(rbd, working, broken, states)
    uniformized = _crew_followed(
        chain,
        _crew_start(rbd, chain, states),
        _crew_patterns(rbd, chain, nested, working, broken, method),
    )
    curves = {
        node: _beside_crews(rbd, node, horizon, counts, states.get(node))
        for node in nested
    }
    return _chain_transient.CrewCurve(rbd, uniformized, curves)


def _crew_patterns(
    rbd, chain, nested: list, working, broken, method: str
) -> list:
    """The crews' chain's vectors for each pattern of the ``nested``
    RBDs up and down (see ``_chain_transient.pattern_weights``): whether
    the system is up in each state, for every pattern, then whether it is
    down, then the rate of its failures by the chain's components (see
    ``_chain_transient.CrewSystem``)."""
    size = len(chain.probabilities)
    ups, downs, failing = [], [], []
    for pattern in range(2 ** len(nested)):
        up, down, importance = _crew_vectors(
            rbd,
            chain,
            {
                node: np.full(size, float((pattern >> j) & 1))
                for j, node in enumerate(nested)
            },
            working,
            broken,
            method,
        )
        ups.append(up)
        downs.append(down)
        failing.append(_crew_failing(rbd, chain, importance))
    return ups + downs + failing


def _no_crew_window(
    rbd, node=None, what: str = "the expected events"
) -> NoReturn:
    """Raise that with limited repair crews, ``what`` over time (from
    their chain) cannot take in a nested RBD (``node``), or (no
    ``node``) be given to another RBD that has this one nested, as
    yet."""
    where = (
        "which has no place, as yet, for those of a nested RBD (#162): "
        f"node {node!r} is one"
        if node is not None
        else "which gives none to an RBD this one is nested in, as yet "
        "(#162)"
    )
    raise NotImplementedError(
        f"With {rbd.repair_crews} repair crew(s) for "
        f"{len(_crews._crew_served(rbd))} components, {what} over time come "
        f"from the crews' Markov chain, {where}. Simulate them with "
        "availability() or cost(); the availability over time and the "
        "long-run values are exact."
    )


_SIMULATE_COUNTS = (
    "estimate them by simulation, with availability() or cost()."
)


def _groups_window(
    rbd,
    ends: np.ndarray,
    working_nodes,
    broken_nodes,
    method: str,
    states: dict,
    nodes: bool,
    groups: Optional[dict],
    causes: bool = False,
) -> Tuple[dict, dict]:
    """``_window``'s curves and counts with common-cause groups (#158):
    the system's down time, failures and planned outages over its groups'
    joint states (see ``_ccf_chain.GroupsSystem``), and each node's own
    curve for its own events and down time: a member's alone is a unit's
    failing at its total rate (see ``_requirements._own_failures``), from
    its own state."""
    working, broken = set(working_nodes), set(broken_nodes)
    horizon = float(np.max(ends)) if len(ends) else 0.0
    system_curve = _ccf_groups._groups_curve(
        rbd, horizon, working, broken, method, states, counts=True
    )
    totals = _windows._window_counts(
        rbd,
        system_curve.curves,
        ends,
        working,
        broken,
        nodes=nodes,
        groups=groups,
        crew=system_curve.system,
        causes=causes,
    )
    curves = dict(system_curve.curves)
    states = _ccf_groups.as_found(rbd, states)
    for member in (m for group in rbd._joint_groups for m in group.members):
        own = _availability_curves(
            _requirements._own_failures(rbd, member, _SIMULATE_COUNTS, states),
            horizon,
            set(rbd.components) - {member},
            counts=True,
            state=states,
            groups=True,
        )
        curves.update(own)
    return curves, totals


def _crew_window(
    rbd,
    ends: np.ndarray,
    working_nodes,
    broken_nodes,
    method: str,
    states: dict,
    nodes: bool,
    groups: Optional[dict],
    causes: bool = False,
) -> Tuple[dict, dict]:
    """``_window``'s curves and counts with limited repair crews, from
    their chain over time: the system's down time and failures (the
    integral of the rate of its failures in each state, as
    ``system_failure_frequency`` has it), and each component's down
    time and failures (at its rate in each state), each a repair. No
    component has scheduled maintenance or tests. A call-out crew that
    costs anything is
    counted too (``"call_out"``: what it has cost by each end), from the
    chain's last vector, the rate at which it costs in each state."""
    working, broken = set(working_nodes), set(broken_nodes)
    forced = working | broken
    nested = _require_crew_over_time(rbd, frozenset(forced), "window")
    chain = _crews._crew_chain(rbd, working, broken, states)
    # Whether each of the chain's components is down, and the rate it fails
    # at, in each state.
    own_down = 1.0 - chain.up.astype(float)
    own_failures = chain.counted(chain.struck())
    called = (
        [_crews._call_out_counted(rbd, chain)]
        if _crews._call_out_priced(rbd)
        else []
    )
    # (The components' failures are the last of the chain's vectors, but
    # for the call-out crew's.)
    last = -len(called) - len(chain.nodes)
    if nested:
        # The nested RBDs, independent of the chain, counted as nodes,
        # with the system worked out over the chain (#162).
        each = (
            _crew_each(rbd, chain, nested, working, broken, method)
            if causes
            else []
        )
        uniformized = _crew_followed(
            chain,
            _crew_start(rbd, chain, states),
            _crew_patterns(rbd, chain, nested, working, broken, method)
            + [own_down]
            + each
            + [own_failures]
            + called,
        )
        system = _chain_transient.CrewSystem(
            uniformized,
            nested,
            chain.nodes,
            _cause_keys(rbd, chain) if causes else (),
        )
        horizon = float(np.max(ends)) if len(ends) else 0.0
        curves = {
            node: _beside_crews(rbd, node, horizon, True, states.get(node))
            for node in nested
        }
        totals = _windows._window_counts(
            rbd,
            curves,
            ends,
            working,
            broken,
            nodes=nodes,
            groups=groups,
            crew=system,
            causes=causes,
        )
        for k, node in enumerate(chain.nodes):
            curves[node] = _chain_transient.CrewNodeEvents(
                uniformized, last + k
            )
        if called:
            totals["call_out"] = np.maximum(
                uniformized.integrals(ends)[:, -1], 0.0
            )
        return curves, totals
    _, down, importance = _crew_vectors(
        rbd, chain, {}, working, broken, method
    )
    failing = _crew_failing(rbd, chain, importance)
    each = [_crew_failing_each(rbd, chain, importance)] if causes else []
    uniformized = _crew_followed(
        chain,
        _crew_start(rbd, chain, states),
        [down, failing, own_down] + each + [own_failures] + called,
    )
    totals = uniformized.integrals(ends)
    zero = np.zeros(len(ends))
    counts: dict = {
        "down": np.clip(totals[:, 0], 0.0, ends),
        "failures": np.maximum(totals[:, 1], 0.0),
        "planned": zero,
        "downtime": {},
        "overlaps": {name: zero for name in groups or {}},
    }
    if called:
        counts["call_out"] = np.maximum(totals[:, -1], 0.0)
    if causes:
        base = 2 + len(chain.nodes)
        counts["caused"] = {
            key: np.maximum(totals[:, base + k], 0.0)
            for k, key in enumerate(_cause_keys(rbd, chain))
        }
    curves = {}
    for k, node in enumerate(chain.nodes):
        curves[node] = _chain_transient.CrewNodeEvents(uniformized, last + k)
        if nodes:
            counts["downtime"][node] = np.clip(totals[:, 2 + k], 0.0, ends)
    return curves, counts


#: The most grid points for a minimally repaired component's point
#: availability with repairs that take time (see
#: ``_minimal_repair_curve``): each power of its repair time summed costs
#: a few FFTs of the grid.
_MINIMAL_POINTS = 2**16


def _minimal_repair_curve(rbd, node, horizon: float, counts: bool):
    """A minimally repaired component's point availability and expected
    failures from new over ``[0, horizon]`` (see ``MinimalRepairCurve``), or
    one's repaired by Kijima I (``_virtual_age.FailureTimes``):
    exact, as its life's cumulative hazard, with minimal repairs in no time;
    with
    repairs that take time (``minimal_curve``), on a grid of ``_POINT_STEPS``
    steps over its typical up time (no coarser than 1024 steps over the
    window) to the horizon, as the curve never settles."""
    _requirements._require_minimal_repair(rbd, node)
    component = rbd.components[node]
    life, q = component.reliability, rbd._imperfect[node].q
    scale = _up_scale(life, None)

    def failures(until: Optional[float] = None):
        """When it fails, in the time it runs."""
        if q >= 1.0:
            return PoissonFailures(life)
        try:
            return failure_times(life, q, until)
        except NotImplementedError as error:
            raise NotImplementedError(
                f"Component {node!r} is repaired by Kijima I (q = {q:g}), "
                f"but {error}. Estimate its values over time by simulation, "
                "with availability() or cost()."
            ) from None

    if not _requirements._repairs_take_time(component):
        if not (np.isfinite(scale) and scale > 0.0):
            scale = horizon if horizon > 0.0 else 1.0
        return MinimalRepairCurve(failures(), scale, _POINT_STEPS, counts)
    repair = component.time_to_replace
    horizon = max(horizon, 0.0)
    if horizon > 0.0 and np.isfinite(scale):
        horizon = max(horizon, _SOONEST * scale)
    step = horizon / 1024.0 if horizon > 0.0 else np.inf
    if np.isfinite(scale) and scale > 0.0:
        step = min(step, scale / _POINT_STEPS)
    if not np.isfinite(step):
        step = 1.0
    repair_sf = _taking(repair)
    own = guaranteed(life), repair_scale(repair_sf, point_knots(repair)).fixed
    bends = [t for t in own if t is not None and t > step]
    if bends:
        step = on_grid(step, *bends)
    n = _steps_to(max(horizon, 16.0 * step), step)
    if n > _MINIMAL_POINTS:
        step = horizon / _MINIMAL_POINTS
        if np.isfinite(scale) and step > scale / 250.0:
            raise NotImplementedError(
                f"Component {node!r} would need more than "
                f"{_MINIMAL_POINTS} grid points to follow its "
                f"availability to {horizon} (its typical up time is "
                f"about {scale:.3g}): estimate it by simulation, "
                "with availability()."
            )
        n = _MINIMAL_POINTS
    fails = failures(step * (n + 2))
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            return minimal_curve(
                fails,
                point_knots(life),
                repair_sf,
                point_knots(repair),
                step,
                n,
            )
    except NotImplementedError as error:
        raise NotImplementedError(
            f"Component {node!r}: {error}. Estimate its availability "
            "by simulation, with availability()."
        ) from None


def _unit_curve(
    rbd,
    node,
    horizon: float,
    counts: bool = False,
    stages: bool = False,
    start: Optional[NodeState] = None,
    unscheduled: bool = False,
    first: Optional[First] = None,
    switch: Optional[Tuple[float, Any, Any]] = None,
    successors: bool = False,
):
    """A component's point availability from new over ``[0, horizon]``
    (see ``_point_availability.unit_curve``): on a grid of
    ``_POINT_STEPS`` steps over its typical up time, with its
    replacement age on the grid, and only as long as it takes to settle
    at its long-run unavailability (``settled_within``), after which the
    curve holds that value. With ``counts`` it counts the component's expected
    events too, until they grow at their long-run rates (to 1e-7), and
    at those rates after. With ``stages``, a degrading component's
    curve follows its stages too, until they have settled at their
    long-run shares of its up time (to 1e-8). Under block replacement,
    see ``_block_curve``. ``start`` starts it from a state rather than
    new (see ``point_availability``). ``unscheduled`` leaves out its
    preventive maintenance, and follows it to the horizon: the head of a
    block-replacement curve, up to its first block time. ``first``, in
    place of a ``start``, gives the unit at 0 itself (see
    ``_upgraded_curve``). ``switch``, ``(at, life, after)``, gives the
    units put into service from ``at`` the life ``life`` (an upgrade
    that keeps the unit in service, of a component that nothing maintains;
    ``after`` the diagram once upgraded, whose long run the curve settles
    at), see ``unit_curve``. With ``successors``, the curve of a unit under
    age replacement goes on to the horizon, and has what comes of its units
    from then on (its ``leaving``, see ``_kept_curve``)."""
    _requirements._require_time_models(rbd, node)
    _requirements._require_no_opportunities(rbd, node)
    _requirements._require_served(rbd, node, over_time=True)
    component = rbd.components[node]
    if node in rbd._imperfect:
        return _minimal_repair_curve(rbd, node, horizon, counts)
    schedule = None if unscheduled else rbd._preventive.get(node)
    if schedule is not None and schedule.policy in ("block", "condition"):
        return _block_curve(rbd, node, horizon, start)
    age = None if schedule is None else float(schedule.interval)
    duration = None if schedule is None else schedule.duration
    life = component.reliability
    repair = component.time_to_replace
    settled = rbd if switch is None else switch[2]
    try:
        if unscheduled:
            raise ValueError("followed to the horizon")
        _long_run._require_not_upgraded(settled, node)
        # Its long-run probability of being down.
        long_run: Optional[float] = _long_run._node_unavailability(
            settled, node
        )
        rates: Optional[Tuple[float, float, float]] = (
            _long_run._node_frequencies(settled, node) if counts else None
        )
    except (ValueError, NotImplementedError):
        long_run, rates = None, None
    stage_model = None
    if stages:
        _requirements._require_unscheduled_stages(rbd, node)
        stage_model = life
    if start is not None and start.stationary:
        # Long in service: in its long-run state throughout.
        if long_run is None:
            _long_run._node_availability(rbd, node)  # raises why it has none
        failures, maintained, _ = _long_run._node_frequencies(rbd, node)
        return SteadyCurve(
            float(long_run),  # type: ignore[arg-type]
            failures,
            maintained,
            takedown=duration is not None,
            failed=_long_run._node_failed(rbd, node),
            fractions=(
                None if stage_model is None else stage_model.stage_fractions()
            ),
        )
    if first is None and start is not None and _draws_start(start):
        back = _back_after(rbd, node, start)
        if back is not None:
            # Down until a known time, and a new unit from it (of the life in
            # service then).
            served = rbd
            if switch is not None and back < switch[0]:
                switch = (switch[0] - back, *switch[1:])
            elif switch is not None:
                served, switch = switch[2], None
            new = _unit_curve(
                served,
                node,
                max(horizon - back, 0.0),
                counts,
                stages,
                unscheduled=unscheduled,
                switch=switch,
            )
            return BackCurve(new, back, planned=start.maintenance)
    if not (stages or unscheduled or first or switch):
        fixed = _fixed_cycle_curve(life, repair, age, horizon, start)
        if fixed is not None:
            return fixed
    # Whether every unit put into service has the component's own life.
    alike = (
        first is None
        and switch is None
        and not (start is not None and start.own_life)
    )
    if first is None and _draws_start(start):
        first = _first_unit(
            rbd,
            node,
            start,  # type: ignore[arg-type]
            life,
            point_knots(life),
            age,
            stage_model,
        )
    elif first is None and start is not None and start.due_in is not None:
        # New, with its replacement moved.
        first = First(
            lambda x: _cdf_values(life, x),
            point_knots(life),
            _first_due(start, age),
            stages=None if stage_model is None else life.stage_probabilities,
            pdf=lambda x: density(life, x),
        )
    scale = _up_scale(life, age)
    if age is None and switch is None:
        scale = max(scale, _steep_scale(life) / _STEEP)
    if first is not None and start is not None and start.own_life:
        # The grid follows the first life too, which may be the shorter.
        own, _ = _overrides.life_now(node, component, start)
        first_scale = _up_scale(own, None)
        if np.isfinite(first_scale) and first_scale > 0.0:
            scale = (
                first_scale
                if not np.isfinite(scale)
                else min(scale, first_scale)
            )
    switched = None
    if switch is not None:
        new_life = switch[1]
        new_scale = _up_scale(new_life, age)
        if np.isfinite(new_scale) and new_scale > 0.0:
            scale = (
                new_scale if not np.isfinite(scale) else min(scale, new_scale)
            )
        switched = (
            float(switch[0]),
            lambda x: _cdf_values(new_life, x),
            point_knots(new_life),
            lambda x: density(new_life, x),
        )
    if schedule is not None:
        up, cycle, _, _ = _long_run._maintenance_cycle(
            settled, node, settled._preventive[node]
        )
    else:
        up = model_mean(settled.components[node].reliability)
        cycle = up + model_mean(repair)
    curve = _followed_curve(
        node,
        life,
        repair,
        horizon,
        scale,
        cycle,
        long_run,
        rates,
        age=age,
        duration=duration,
        counts=counts,
        stage_model=stage_model,
        first=first,
        switch=switched,
        successors=successors,
        tasks=(
            _requirements._served(rbd, node)
            if node in rbd._restoring
            else None
        ),
    )
    if curve.failed_curve is not None and long_run is not None:
        curve.failed_curve.long_run_down = _long_run._node_failed(rbd, node)
    if alike:
        curve.constant = _constant_rate(life)
    return curve


def _fixed_cycle_curve(
    life, repair, age: Optional[float], horizon: float, start
) -> Optional[FixedCycleCurve]:
    """The curve of a unit whose life and repair always last the same, its
    replacement ``age`` (if any) one it never lives past; up at 0, new or at
    an age. None for any other."""
    lasts = _fixed_length(life)
    instant = _repair_rate(repair) == np.inf
    takes = 0.0 if instant else _fixed_length(repair)
    if lasts is None or takes is None or (age is not None and age < lasts):
        return None
    if start is not None and (
        not start.alive or start.own_life or start.due_in is not None
    ):
        return None
    used = 0.0 if start is None else float(start.age)
    return FixedCycleCurve(lasts, takes, lasts - used, horizon)


def _lasting(model, x: np.ndarray) -> np.ndarray:
    """A model's survival function at ``x``."""
    return _sf_values(model.sf, x)


def _taking(model) -> Callable:
    """How likely a repair or replacement (``model``) is to go on, as a curve
    asks for it: its survival function, which keeps what it is asked for
    again, and has its CDF as itself (``on_grids``)."""
    return on_grids(_lasting, model, powers=3, over=_cdf_values)


def _followed_curve(
    node,
    life,
    repair,
    horizon: float,
    scale: float,
    cycle: float,
    long_run: Optional[float],
    rates: Optional[Tuple[float, float, float]],
    age: Optional[float] = None,
    duration=None,
    counts: bool = False,
    stage_model=None,
    first: Optional[First] = None,
    switch: Optional[Tuple[float, Callable, Any, Callable]] = None,
    successors: bool = False,
    steps: Optional[int] = None,
    tasks=None,
):
    """``_point_availability.unit_curve`` of a unit of ``life`` and
    ``repair`` over ``[0, horizon]``: on a grid of ``steps`` steps
    (``_POINT_STEPS``, if not given) over
    ``scale``, its typical up time (and ``_FAILING_STEPS`` over the ages it
    may fail at before it is replaced), until it has settled at
    ``long_run``, its long-run probability of being down (None, or with
    ``successors``: to the horizon), some ``cycle``s of its up and down times
    on (past any ``switch``), after which its events go on at ``rates``. The
    ``tasks`` at its ``age`` that restore it only partly are as
    ``_partial_maintenance.Tasks`` has them (None: they renew it). The rest as
    ``_unit_curve`` has them."""
    up_sf = life.sf
    up_splits = point_knots(life)

    up_cdf = on_grids(_cdf_values, life)
    repair_sf = _taking(repair)

    def up_pdf(x):
        return density(life, x)

    maintenance_sf = None
    if duration is not None:
        maintenance_sf = _taking(duration)
    horizon = max(horizon, 0.0)
    if horizon > 0.0 and np.isfinite(scale):
        horizon = max(horizon, _SOONEST * scale)
    step = horizon / 1024.0 if horizon > 0.0 else np.inf
    if np.isfinite(scale):
        step = min(step, scale / (steps or _POINT_STEPS))
    if not np.isfinite(step):
        step = 1.0
    if age is not None:
        failing = (age - guaranteed(before_nudge(life))) / _FAILING_STEPS
        if 0.0 < failing < step:
            step = max(failing, step / _FAILING_FINER)
    # The curve bends at the replacement age, if the grid comes to that, at a
    # fixed repair time and at each multiple of a life's guaranteed time, by
    # which no more units than that can have failed: on the grid, the first
    # two of these that there are (the first alone, where no step has both).
    lasting = repair_scale(repair_sf, point_knots(repair))
    if age is not None and age < horizon:
        step = soon_step(up_cdf, lasting, step, horizon)
    comes = age is not None and age <= max(horizon, 16.0 * step) + 4.0 * step
    own = (age if comes else None, lasting.ends, guaranteed(life))
    bends = [t for t in own if t is not None and t > step]
    if bends:
        step = on_grid(step, *bends[:2])
    # Units that each reach their age are maintained at nearly fixed
    # times, which the curve follows until they have all but ended: where
    # they are down then, for the maintenance or as one put in is dead on
    # arrival (and is repaired; those live reach their age).
    survive, dead = 0.0, float(up_cdf(np.zeros(1))[0])
    takes_time = duration is not None or dead > 0.0
    if age is not None and takes_time and dead < 1.0:
        survive = float(_sf_values(up_sf, np.array([age]))[0]) / (1.0 - dead)
    end = max(horizon, 16.0 * step)
    served, reaches = None, np.empty(0)
    if tasks is not None and age is not None:
        times = maintenance_sf and (maintenance_sf, point_knots(duration))
        served = partial(_partial_maintenance.Served, life, tasks, times)
        reaches = _partial_maintenance.reached(
            life, tasks, int(end // age) + 1
        )

    def on_schedule(end: float) -> float:
        """The chance that one put in at 0 has yet to fail by ``end``, and its
        tasks so to be spread out."""
        if age is None:
            return 0.0
        if served is not None:
            n = int(end // age)
            return float(reaches[n]) if n < len(reaches) else 0.0
        return survive ** (end // age)

    settles = on_schedule(horizon) < 1e-10
    settles = settles and not successors
    changed = 0.0 if switch is None else switch[0]
    if long_run is not None and settles and np.isfinite(cycle) and cycle > 0.0:
        first_end = max(8.0 * cycle, 16.0 * step)
        if served is not None and age is not None:
            few = np.append(reaches, 0.0) < settled_within(long_run)
            faded = float(np.argmax(few))
            first_end = max(first_end, faded * age / 0.75 + cycle)
        elif age is not None and survive > 0.0:
            # Those on schedule fade by ``survive`` each age, whatever the
            # rest does: to where they have three quarters of the way along,
            # and a cycle more (as ``_settling_end``).
            faded = math.log(settled_within(long_run)) / math.log(survive)
            first_end = max(first_end, faded * age / 0.75 + cycle)
        end = min(end, changed + first_end)
    while True:
        n = _steps_to(end, step)
        if n > _POINT_MAX:
            step = end / _POINT_MAX
            if age is not None and step < age:
                step = age / np.floor(age / step)
            if np.isfinite(scale) and step > scale / 250.0:
                raise NotImplementedError(
                    f"Component {node!r} would need more than "
                    f"{_POINT_MAX} grid points to follow its "
                    f"availability to {end} (its typical up time is "
                    f"about {scale:.3g}): estimate it by simulation, "
                    "with availability()."
                )
            n = _steps_to(end, step)
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                curve = unit_curve(
                    up_cdf,
                    up_splits,
                    repair_sf,
                    point_knots(repair),
                    step,
                    n,
                    age=age if served is None else None,
                    maintenance_sf=maintenance_sf,
                    maintenance_splits=(
                        () if duration is None else point_knots(duration)
                    ),
                    counts=counts,
                    stages=(
                        None
                        if stage_model is None
                        else stage_model.stage_probabilities
                    ),
                    first=first,
                    switch=switch,
                    up_pdf=up_pdf,
                    successors=successors,
                    served=served,
                )
        except NotImplementedError as error:
            raise NotImplementedError(
                f"Component {node!r}: {error}. Estimate its availability "
                "by simulation, with availability()."
            ) from None
        events = curve.unit_events
        if events is not None and rates is not None:
            events.failure_rate, events.preventive_rate = rates[:2]
        if (
            curve.stages is not None
            and stage_model is not None
            and long_run is not None
        ):
            curve.stages.fractions = stage_model.stage_fractions()
        if end >= horizon:
            break
        tail = curve.times[len(curve.times) - len(curve.times) // 4 :]
        if (
            long_run is not None
            and tail[0] > changed
            and np.all(
                np.abs(curve.down_at(tail) - long_run)
                < settled_within(long_run)
            )
            and on_schedule(end) < 1e-10
            and (events is None or events.settled())
            and (curve.stages is None or curve.stages.settled())
        ):
            break
        end = min(horizon, _settling_end(curve, long_run, cycle, end))
    curve.long_run_down = long_run
    if curve.unit_events is not None and long_run is None:
        # Followed to the horizon: no rates past it.
        curve.unit_events.failure_rate = None
        curve.unit_events.preventive_rate = None
    return curve


def _new_unit_curve(
    life,
    repair,
    horizon: float,
    node=None,
    first: Optional[First] = None,
    switch: Optional[Tuple[float, Any]] = None,
):
    """The curve over ``[0, horizon]``, with its expected events, of a unit of
    ``life`` and ``repair`` that nothing maintains, put into service as new at
    0, or ``first`` (once what is left of its down time is over, say); with
    ``switch``, ``(at, new_life)``, the units put in from ``at`` have that
    life."""
    scale = _up_scale(life, None)
    switched = None
    if switch is not None:
        at, new_life = switch
        scales = np.array([scale, _up_scale(new_life, None)])
        scales = scales[np.isfinite(scales) & (scales > 0.0)]
        scale = float(scales.min()) if scales.size else float("nan")
        switched = (
            float(at),
            lambda x: _cdf_values(new_life, x),
            point_knots(new_life),
            lambda x: density(new_life, x),
        )
    down = model_mean(repair)
    cycle = model_mean(life) + down
    long_run = rates = None
    if switch is None and never_fails(life) == 0.0 and np.isfinite(cycle):
        long_run, rates = down / cycle, (1.0 / cycle, 0.0, 0.0)
    curve = _followed_curve(
        node,
        life,
        repair,
        horizon,
        scale,
        cycle,
        long_run,
        rates,
        counts=True,
        first=first,
        switch=switched,
        steps=_BETWEEN_DATES_STEPS,
    )
    if curve.failed_curve is not None:
        curve.failed_curve.long_run_down = long_run
    return curve


def _block_curve(rbd, node, horizon: float, start: Optional[NodeState] = None):
    """A component's point availability from new under block
    replacement, over ``[0, horizon]`` (see
    ``_block_replacement.block_availability``), or replaced on condition
    (#161, see ``_condition_replacement.condition_availability``); in
    its long-run state (a stationary ``start``), its settled interval from
    its phase on; from another state, its own curve up to its first
    block time or inspection, and the schedule's from there (see
    ``StartedBlockCurve``). Replaced on condition by its level (see
    ``_level_replacement``), the unit up at the start is at its measured
    level (``y0`` if new), which its first inspection reads."""
    component = rbd.components[node]
    schedule = rbd._preventive[node]
    if (
        schedule.policy == "block"
        and (
            schedule.times is not None
            or schedule.shuts is not None
            or schedule.upgrade_at is not None
            or (start is not None and start.due_in is not None)
        )
    ) or (schedule.policy == "condition" and schedule.times is not None):
        # Its own plan's times, a shutdown's given times (renewed there,
        # or inspected and kept unless due), the starts of several
        # shutdowns, or its calendar with the next replacement moved.
        return _plan_curve(rbd, node, horizon, start)
    duration = schedule.duration
    stationary = start is not None and start.stationary
    life = component.reliability
    models = (life, component.time_to_replace, duration, schedule.interval)

    def followed(horizon: float, head=None):
        if schedule.level is not None:
            return level_model(rbd, node).availability(horizon, head)
        if schedule.policy == "condition":
            return condition_availability(
                *models,
                float(schedule.threshold),
                horizon,
                node,
                head,
                older_than=schedule.older_than,
            )
        return block_availability(*models, horizon, node, head)

    if not stationary:
        # Its own curve up to its first block time, whose grid is fine
        # from the start (see StartedBlockCurve), and the schedule's after.
        start = start or NodeState()
        if schedule.shutdown is not None:
            # The shut's calendar places it (since_scheduled is refused).
            length = schedule.offset or schedule.interval
        else:
            length = schedule.interval - (start.since_scheduled or 0.0)
            if not start.alive:
                # Down, it misses the one due now.
                length = length or schedule.interval
        head, reached = _to_the_first(rbd, node, start, length)
        # Up to the last time asked for, on the clock it is read on.
        last = since_block(np.array(horizon), length, schedule.interval)
        result = followed(max(float(last), 0.0), reached)
        return StartedBlockCurve(head, BlockCurve(result), length)
    assert start is not None
    since = start.since_scheduled or 0.0
    if schedule.shutdown is not None and schedule.offset:
        # Its last replacement on the shut's calendar was period - offset
        # before 0.
        since = schedule.interval - schedule.offset
    settled = _long_run._settled_curve(rbd, node)
    if since == schedule.interval:
        return settled  # from the one due now on
    return ShiftedCurve(settled, since)


def _to_the_first(rbd, node, start: NodeState, length: float, switch=None):
    """The curve of a component replaced on a calendar and started from a
    state, up to its first block time or inspection, ``length`` after 0
    (``switch``, see ``_unit_curve``), and how it reaches it (see
    ``_reaching``). Due now, it is up at it, as one that has been up through
    the interval before it is."""
    if not length:
        head: Any = SteadyCurve(0.0)
        interval = float(rbd._preventive[node].interval)
        return head, BlockHead(interval, head, None, (1.0, float(start.age)))
    head = _unit_curve(
        rbd,
        node,
        length,
        counts=True,
        start=None if start.new else start,
        unscheduled=True,
        switch=switch,
    )
    return head, _reaching(rbd, node, start, head, length)


def _reaching(rbd, node, start: NodeState, head, length: float):
    """How a component replaced on a calendar and started from a state
    reaches its first block time or inspection, ``length`` after 0, by its
    own curve up to there, ``head``: as a ``BlockHead``."""
    life = rbd.components[node].reliability
    schedule = rbd._preventive[node]
    under_way = _under_way(rbd, node, start)
    if schedule.policy == "block":
        return BlockHead(length, head, under_way)
    # The unit in service at 0, of its age or at its level then; or the one
    # put into service, new, when what it was in then ends, if that is at a
    # time known: and how long it is in service before the inspection.
    age, level, run = start.age, start.level, length
    if under_way is not None:
        age, level = 0.0, None
        fixed = under_way.time.fixed
        run = 0.0 if fixed is None else under_way.since + length - fixed
    first = None
    if run > 0.0 and schedule.level is not None:
        first = float(life.y0 if level is None else level), run
    elif run > 0.0:
        ages = float(age) + np.array([0.0, run])
        alive = _sf_values(life.sf, ages)
        first = float(alive[1] / alive[0]), float(ages[1])
    return BlockHead(length, head, under_way, first)


def _plan_curve(
    rbd,
    node,
    horizon: float,
    start: Optional[NodeState] = None,
    kept: Optional[Tuple[float, Any, Any]] = None,
):
    """A component's point availability over ``[0, horizon]``, replaced
    at the times of its plan (its ``"replace_at"``, or those of the
    shutdown it is renewed at) if it is up at them and after the last no
    more: the unit's own curve reaches the first time, from new or from a
    state, and from there it is followed stretch by stretch, each from
    one of the times to the next (as ``_block_curve`` follows block
    replacement; see ``_block_replacement.plan_availability``). The stretch
    after the last time is as long as the longest of the others, doubled
    until it reaches the horizon, so that nearby horizons are worked out on
    the same grid, with that stretch's step.

    ``kept``, ``(at, life, after)``: block replacement on its interval
    with an upgrade that keeps the unit in service (``rbd`` the diagram
    before it): the units put into service from ``at`` have ``life``,
    the stretch that holds ``at`` split there (``plan_availability``'s
    ``switch``, or the head's, ``_unit_curve``'s), and every later
    stretch's units of that life."""
    if not math.isfinite(horizon):
        _requirements._require_no_plans(rbd)
    component = rbd.components[node]
    schedule = rbd._preventive[node]
    duration = schedule.duration
    times, taken = _plan_times(
        schedule, horizon, on_period=kept is not None, start=start
    )
    start = start or NodeState()
    if start.due_in is None or not start.alive:
        # A shut at 0 does not replace the unit, new or as its state says
        # then: the simulation's tasks fall due after 0 (_Preventive.due).
        # One moved to now does, unless the unit is down.
        taken = [d for t, d in zip(times, taken) if t > 0.0]
        times = times[times > 0.0]
    if not times.size:
        return _unit_curve(
            rbd,
            node,
            horizon,
            counts=True,
            start=None if start.new else start,
            unscheduled=True,
        )
    # The stretches from one time to the next that start by the horizon (the
    # first, at least), and the one after the last time.
    used = max(int(np.searchsorted(times, max(horizon, 0.0), side="right")), 1)
    lengths = list(np.diff(times)[:used])
    like = None
    if used == len(times):
        like = last = float(np.diff(times, prepend=0.0).max())
        if not last:
            # Replaced now, and no more.
            like = last = float(schedule.interval)
        while last < horizon - times[-1]:
            last *= 2.0
        lengths.append(last)
    begins = times[: len(lengths)]
    models = (component.reliability, component.time_to_replace, duration)
    # After an upgrade, the units put into service have its life.
    upgrade = rbd._upgrades.get(node)
    lives = None
    if upgrade is not None:
        lives = [
            upgrade.life if begin >= upgrade.at else component.reliability
            for begin in begins
        ]
    # A unit kept in service at an upgrade: the stretch that holds it is
    # split there (the first, to the first time, as its own curve is).
    switch = head_switch = None
    if kept is not None:
        at, new_life, after = kept
        lives = [
            new_life if begin >= at else component.reliability
            for begin in begins
        ]
        k = int(np.searchsorted(begins, at, side="right")) - 1
        if k < 0:
            head_switch = kept
        elif begins[k] < at < begins[k] + lengths[k]:
            switch = (k, at - begins[k], new_life)
    length = float(times[0])
    head, reached = _to_the_first(rbd, node, start, length, head_switch)
    if schedule.policy == "condition":
        # Inspected at each time and kept unless due.
        results = condition_plan_availability(
            *models,
            lengths,
            float(schedule.threshold),
            node,
            reached,
            older_than=schedule.older_than,
            last_like=like,
        )
    else:
        results = plan_availability(
            *models,
            lengths,
            node,
            reached,
            like,
            lives,
            # The time each one's replacement takes, where they differ.
            None if schedule.shuts is None else taken[: len(lengths)],
            switch,
        )
    tail = PlanCurve([BlockCurve(r) for r in results], begins)
    return StartedBlockCurve(head, tail, length)


def _upgraded_curve(
    rbd, node, horizon: float, stages: bool, start: Optional[NodeState]
):
    """An upgraded component's point availability and events over
    ``[0, horizon]`` under age replacement or tests (see
    ``_requirements._upgrade_kind``): its own curve up to the upgrade's
    time ``at`` (the diagram before its upgrades), and from there the
    new life's, from the states the unit may be in then (see
    ``MixedCurve``), as ``StartedBlockCurve`` joins them.

    A unit kept in service past the upgrade (``replace_in_service``
    False) has the life in service when it is put in: one that nothing
    maintains is followed on one grid throughout (see ``_unit_curve``'s
    ``switch``), and one under age replacement as ``_kept_curve`` has it.
    Otherwise, at ``at`` the unit up is replaced: under age replacement as
    at its age (at its cost and in its time; a replacement due then is that
    one), with tests in no time (a unit failed unseen too, uncounted; a
    test due then is not done, the new unit working). A unit in a
    repair, or in its age replacement, at ``at`` is back with the new
    life once it is over: what is left of it is worked out from the
    failures and replacements before ``at`` (see ``_ongoing``), and one that
    ends at a time that is known is followed from it. With tests, the new
    unit is tested on the component's calendar."""
    _requirements._require_upgrade_followed(rbd, node)
    if stages:
        raise NotImplementedError(
            f"Component {node!r} is upgraded at a time, whose stages over "
            "time are not followed across it: estimate them by "
            "simulation, with availability()."
        )
    at = rbd._upgrades[node].at
    before = _long_run.before_upgrades(rbd)
    after = _long_run.after_upgrades(rbd)
    if _requirements._upgrade_kind(rbd, node) == "kept":
        # The unit in service at the upgrade is kept: each unit has the
        # life in service when it is put in.
        kept = (at, rbd._upgrades[node].life, after)
        task = _requirements._kept_task(rbd, node)
        if task != "tests" and start is not None and start.stationary:
            raise NotImplementedError(
                f"Component {node!r} keeps its unit in service past its "
                "upgrade (replace_in_service=False), which is not followed "
                "from its long run (state='stationary'): give its age now "
                "(NodeState(age=...)), or leave it out (new)."
            )
        if task == "block replacement":
            # The block stretch that holds the upgrade split there.
            return _plan_curve(before, node, horizon, start, kept=kept)
        if task == "tests":
            if not _requirements._instant_tests_found(rbd, node):
                return _kept_timed_curve(rbd, node, horizon, start)
            return _kept_tested_curve(rbd, node, start)
        if task == "age":
            return _kept_curve(before, after, node, at, horizon, start)
        return _unit_curve(
            before, node, horizon, counts=True, start=start, switch=kept
        )
    rest = max(horizon - at, 0.0)
    just_before = np.array([np.nextafter(at, 0.0)])
    if node in rbd._inspection and not _requirements._instant_tests_found(
        rbd, node
    ):
        return _swapped_tested_curve(rbd, node, horizon, start)
    if node in rbd._inspection:
        head = _node_curve(
            before,
            node,
            before.components[node],
            at,
            True,
            False,
            False,
            start,
        )
        up = float(head.at(just_before)[0])
        tests = rbd._inspection[node]
        # The new unit's tests: on the component's calendar (shifted by
        # a state's phase, as the simulation's ``_event_loop._due``), the
        # next after ``at`` (one due at ``at`` is not done).
        shift = None if start is None else start.since_scheduled
        if shift or (shift is not None and tests.offset):
            plain = tests.without_offset()
            due = plain.due(at + shift) - shift  # type: ignore[operator]
            if not due > at:
                due += tests.interval
        else:
            due = tests.due(at)
        phase = tests.interval - (due - at)
        tail = _node_curve(
            after,
            node,
            after.components[node],
            rest,
            True,
            False,
            False,
            NodeState(age=0.0, since_scheduled=max(phase, 0.0)),
        )
        return StartedBlockCurve(
            head, MixedCurve([(1.0, tail)], (up, 0.0, 0.0)), at
        )
    head = _unit_curve(before, node, at, counts=True, start=start)
    up = float(head.at(just_before)[0])
    repairing = float(np.clip(failed_at(head, just_before)[0], 0.0, 1.0))
    duration = rbd._preventive[node].duration
    repaired = _ongoing(rbd, node, head, at, start, repairing)
    replaced = _ongoing(
        rbd, node, head, at, start, 1.0 - repairing - up, planned=True
    )
    if up > 0.0:
        # Those up then are replaced too, from ``at``.
        takes = 0.0 if duration is None else _fixed_length(duration)
        if takes is not None:
            replaced.known.append((up, takes))
        else:
            law = Survival(
                partial(_sf_values, duration.sf),
                partial(_cdf_values, duration),
            )
            replaced.varying.append((up, law, point_knots(duration)))

    @functools.cache
    def new():
        return _unit_curve(after, node, rest, counts=True)

    parts = []
    for planned, down in ((False, repaired), (True, replaced)):
        for chance, left in down.known:
            parts.append((chance, BackCurve(new(), left, planned)))
        if down.varying:
            chance, first = _joined_laws(down.varying)
            first = first._replace(maintenance=planned)
            curve = _unit_curve(after, node, rest, counts=True, first=first)
            parts.append((chance, curve))
    action = (up, 0.0, 0.0)
    if duration is not None:
        # (What it takes may be nothing, now and then.)
        some = float(_sf_values(duration.sf, np.zeros(1))[0])
        action = (up, up, up * some)
    return StartedBlockCurve(head, MixedCurve(parts, action), at)


def _swapped_tested_curve(rbd, node, horizon: float, start):
    """An upgraded component with tests that take time or miss failures,
    or repairs that take time, each of a fixed length, whose unit in
    service at the upgrade's time ``at`` is replaced (see
    ``_upgraded_curve``): its tested unit's curve (``TestedUnit``) up to
    ``at``, and from there the new life's, from each state it may be in
    then, as the simulation replaces it (``_event_loop._swapped_at``):

    - up, or failed unseen (a failure a test missed too): replaced at
      ``at``, new on the tests' calendar (a test due at ``at`` is not
      done); a preventive action if it was up;
    - off line for a test: replaced once the test is over, a preventive
      action then;
    - in a test that found it failed, or in its repair (or in the repair
      it started in): back with the new life once that is over.

    The tests and repairs being of fixed lengths, each of those is a
    test before ``at`` (``TestedCurve.under_way``), and the unit's curve
    from each a new unit's put into service then
    (``TestedUnit.curve``'s ``("back", left)``)."""
    at = rbd._upgrades[node].at
    before = _long_run.before_upgrades(rbd)
    after = _long_run.after_upgrades(rbd)
    old = _requirements._tested_unit(before, node, any_kind=True)
    new = _requirements._tested_unit(after, node, any_kind=True)
    assert old is not None and new is not None
    head = _tested_unit_curve(before, node, old, at, start)
    rest = max(horizon - at, 0.0)
    # The new unit's tests: on the calendar, the first after ``at``.
    T = head.interval
    k0 = max(head.k0, int(np.floor((at - head.base) / T)) + 1)
    if not head.base + k0 * T > at:
        k0 += 1
    base = head.base - at
    up = float(head.at(np.array([np.nextafter(at, 0.0)]))[0])
    parts, swaps = [], []
    left = 1.0
    # What is left of tests or repairs of varying length: those of each
    # kind together, as one mixture (the curves are linear in it).
    spread: Dict[bool, list] = {True: [], False: []}
    for wait, chance, planned in head.under_way(at):
        if isinstance(wait, _Spread):
            if wait.fixed is None:
                spread[planned].append((chance, wait))
                left -= chance
                continue
            wait = wait.fixed
        curve = _followed(new, rest, base, k0, ("back", wait))
        parts.append((chance, OffLine(curve, wait) if planned else curve))
        if planned:
            swaps.append((wait, chance))
        left -= chance
    for planned, group in spread.items():
        weight, mixture = _Spread.mixed(group)
        if mixture is None:
            continue
        curve = _followed(new, rest, base, k0, ("back", mixture))
        parts.append((weight, OffLine(curve, mixture) if planned else curve))
        if planned:
            swaps.append((mixture, weight))
    # Up, or failed unseen: replaced at once.
    parts.insert(0, (max(left, 0.0), _followed(new, rest, base, k0)))
    return StartedBlockCurve(
        head, MixedCurve(parts, (up, 0.0, 0.0), swaps), at
    )


def _kept_curve(before, after, node, at: float, horizon: float, start):
    """An upgraded component under age replacement whose unit in service at
    the upgrade's time ``at`` is kept until it fails or comes to its age (see
    ``_upgraded_curve``), ``before`` and ``after`` the diagram before and
    after its upgrade.

    It is the component's own curve up to then. From then on it is down for
    what comes of the units put in before, and of the first put in since, from
    each time that it may be put in (see ``_kept_in_service``). An upgrade to
    the life that it has changes nothing."""
    lives = [rbd.components[node].reliability for rbd in (before, after)]
    if lives[0] is lives[1] or not at < horizon:
        return _unit_curve(before, node, horizon, counts=True, start=start)
    # (One put in at that time has the new life, however either is rounded.)
    since = at / WITHIN
    back = None if start is None else _back_after(before, node, start)
    if back is not None:
        # Down until a time that is known, and then new.
        assert start is not None
        left = max(horizon - back, 0.0)
        if back < since:
            curve = _kept_curve(before, after, node, at - back, left, None)
        else:
            curve = _unit_curve(after, node, left, counts=True)
        return BackCurve(curve, back, planned=start.maintenance)
    plain = _unit_curve(
        before, node, at, counts=True, start=start, successors=True
    )

    @functools.cache
    def new():
        """What follows from a unit put in, new, from then on."""
        return _unit_curve(after, node, horizon - since, counts=True)

    leaving, starts = plain.leaving(at, horizon)
    parts = [(1.0, leaving)]
    # What follows from a unit put in later on, once a curve has it.
    follows = Later()
    for chance, time, later in starts:
        if later is None:
            unit = new()
        else:
            first = First(
                down_sf=later[0], down_splits=later[1], later=follows
            )
            unit = _unit_curve(
                after, node, horizon - time, counts=True, first=first
            ).without_first_dip()
        follows = unit.later
        parts.append((chance, BackCurve(unit, time, down=False)))
    return KeptCurve(plain, parts, since)


def _kept_timed_curve(rbd, node, horizon: float, start):
    """An upgraded component with tests or repairs that take time, or
    tests that miss failures, whose unit in service at the upgrade's
    time ``at`` is kept until a test finds it failed (see
    ``_upgraded_curve``): each unit has the life in service when it is
    put into service, once the test that found its predecessor failed
    and the repair are over.

    Up to the first unit put in from ``at`` on, the component is its own
    tested unit (``TestedUnit``, the old life throughout); from there, a
    new unit's line on the same tests, of the old life or the new. So it
    is the component's own curve, less the curve from those first units
    with the old life, plus theirs with the new (``SwitchedCurve``); the
    curves are linear in their starts, and before a start each is down,
    which the two cancel. Those units (``_hidden_tests.kept_starts``)
    are what the tests before ``at`` that found failures put in from it,
    and what the tests from ``at`` that find the failure of a unit put in
    before it do (``TestedUnit.curve``'s ``("back", starts)``)."""
    at = rbd._upgrades[node].at
    before = _long_run.before_upgrades(rbd)
    after = _long_run.after_upgrades(rbd)
    old = _requirements._tested_unit(before, node, any_kind=True)
    new = _requirements._tested_unit(after, node, any_kind=True)
    assert old is not None and new is not None
    plain = _tested_unit_curve(before, node, old, horizon, start)
    if not at < horizon:
        return plain
    pre, found, A = kept_starts(old, plain, at, horizon)
    if not pre and not found.any():
        return plain
    olds = starts_on(old.setup, pre, found, A)

    def back(setup):
        own = setup is old.setup
        return "back", olds if own else starts_on(setup, pre, found, A)

    given = horizon, plain.base, plain.k0, back
    return SwitchedCurve(
        plain, _followed(old, *given), _followed(new, *given), olds.weight
    )


def _kept_tested_curve(rbd, node, start):
    """An upgraded component with tests and repairs in no time that find
    every failure, whose unit in service at the upgrade's time ``at`` is
    kept until a test finds it failed (see ``_upgraded_curve``): the
    renewals are at the tests, the unit put in at one with the life in
    service then (a test at ``at`` renews with the new life).

    The component's own curve (``TestedLifeCurve``, the old life
    throughout) is right but for the units put in from ``at``. The
    renewals from ``at`` whose unit was put in before it, ``b_n``, start
    those: so it is that curve, less those starts' renewal curve with
    the old life, plus theirs with the new (``SwitchedCurve``). ``b_n``
    is the first unit's chance of being found at the ``n``-th test, and
    that of each unit renewed at a test before ``at`` (``r_m``), ``sum_m
    r_m f_{n - m}``, ``f_k`` a unit's chance of being found at its
    ``k``-th test."""
    from repyability.rbd._hidden_life import TestedLife, TestedLifeCurve

    upgrade = rbd._upgrades[node]
    at = upgrade.at
    before = _long_run.before_upgrades(rbd)
    interval = float(rbd._inspection[node].interval)
    old = TestedLife(before.components[node].reliability, interval)
    plain = _tested_life_curve(before, node, old, start)
    T, first = interval, plain.first
    # The tests strictly before ``at``, and the renewals at them.
    J = int(np.ceil((at - first) / T)) if at > first else 0
    while J > 0 and not first + (J - 1) * T < at:
        J -= 1
    while first + J * T < at:
        J += 1
    K = len(old.up)
    fails = np.maximum(
        np.where(
            old.down[:-1] <= 0.5, np.diff(old.down), old.up[:-1] - old.up[1:]
        ),
        0.0,
    )
    n = np.arange(J + 1, J + K + 1)
    tests = first + (np.concatenate([[J], n]) - 1) * T
    down = np.clip(plain.initial_down(tests), 0.0, 1.0)
    if J == 0:
        down[0] = 0.0
    b = np.maximum(np.diff(down), 0.0)
    if J > 0:
        m = np.arange(max(1, J - K + 2), J + 1)
        r = plain._r(m)
        lag = n[:, None] - m[None, :]
        inside = (lag >= 1) & (lag <= len(fails))
        b = b + (
            np.where(inside, fails[np.clip(lag - 1, 0, len(fails) - 1)], 0.0)
            @ r
        )
    total = np.concatenate([[0.0], np.cumsum(b)])

    def started(x):
        # The starts by each time: those at the tests up to it.
        x = np.asarray(x, dtype=float)
        count = np.floor((x - first) / T + 1e-9) + 1.0 - J
        return total[np.clip(count, 0, len(b)).astype(np.int64)]

    def nothing(x):
        return np.zeros(np.shape(x))

    new = TestedLife(upgrade.life, interval)
    return SwitchedCurve(
        plain,
        TestedLifeCurve(old, first, nothing, started, nothing),
        TestedLifeCurve(new, first, nothing, started, nothing),
    )


def _own_down(rbd, node, start: NodeState):
    """The survival function of what is left of the repair or
    replacement a component started in (see ``_first_unit``)."""
    model = _down_model(rbd, node, start)
    r = float(start.down_for)
    left = float(_sf_values(model.sf, np.array([r]))[0])

    def sf(s):
        return _sf_values(model.sf, r + np.asarray(s, dtype=float)) / left

    return sf


#: The cells a down period's start is counted in, back from the time at
#: which what is left of it is worked out (see ``_ongoing``).
_ONGOING_CELLS = 2000


class _Ongoing(NamedTuple):
    """The down periods of one kind that a unit may be in at a time: those
    that end at a time that is ``known``, each ``(chance, how long after)``;
    and the others, ``varying``, each ``(chance, sf, splits)``, the survival
    function of what is left of it and its quantiles."""

    known: list
    varying: list


def _joined_laws(laws: list) -> Tuple[float, First]:
    """The chance that a unit is in one of some down periods (see
    ``_Ongoing.varying``), and its start in what is left of it."""
    chance = sum(share for share, *_ in laws)

    def left(s):
        return sum(share * sf(s) for share, sf, _ in laws) / chance

    def over(s):
        return sum(share * sf.ended(s) for share, sf, _ in laws) / chance

    splits = np.unique(np.concatenate([own for *_, own in laws]))
    return chance, First(down_sf=Survival(left, over), down_splits=splits)


def _ongoing(
    rbd, node, head, at: float, start, chance: float, planned: bool = False
) -> _Ongoing:
    """What is left at ``at`` of the repairs (``planned``, the replacements)
    that a unit's curve ``head``, from the state ``start``, has under way just
    before it, with the ``chance`` that one is.

    The probability that one started before ``at`` is still going on a
    time ``s`` after it is the integral of ``P(T > at - u + s)`` against
    the expected starts by ``u``: those at exact times (the curve's
    atoms) each on its own, the rest at a constant rate in each of
    ``_ONGOING_CELLS`` cells back from ``at``, each cell's integral of
    ``P(T > v)`` exact (``integral_0^x P(T > v) dv`` at the cells'
    ends), tabulated a cell apart in ``s`` and a monotone cubic between
    (so a survival function still). Those that start at an exact time and
    take a fixed one end at a known time."""
    from repyability.rbd._block_replacement import _cumulative

    model, key = rbd.components[node].time_to_replace, "failures"
    if planned:
        model, key = rbd._preventive[node].duration, "planned"
    fixed = None if model is None else _fixed_length(model)
    if model is None or fixed == 0.0 or not chance > 0.0:
        return _Ongoing([], [])
    # Whether it started in one at 0.
    own = start is not None and not start.alive
    own = own and bool(start.maintenance) == planned
    reach = fixed
    if reach is None:
        reach = float(np.ravel(model.qf(np.array([1.0 - 1e-12])))[0])
    if not (np.isfinite(reach) and reach > 0.0):
        reach = at

    def survives(v):
        return np.clip(_sf_values(model.sf, np.asarray(v, dtype=float)), 0, 1)

    h = min(reach, at) / _ONGOING_CELLS
    cells = min(_ONGOING_CELLS + 1, int(np.floor(at / h + 1e-9)))
    lags = int(np.ceil(reach / h)) + 1
    edges = at - h * np.arange(cells + 1)
    atoms = head.atoms(at)
    weights = atoms.planned if planned else atoms.failure + atoms.arriving
    keep = weights > 0.0
    times, weights = atoms.times[keep], weights[keep]
    order = np.argsort(times, kind="stable")
    times, weights = times[order], weights[order]
    running = np.concatenate([[0.0], np.cumsum(weights)])
    counts = np.asarray(head.events(edges)[key], dtype=float)
    counts = counts - running[np.searchsorted(times, edges, side="left")]
    density = np.maximum(counts[:-1] - counts[1:], 0.0) / h
    grid = h * np.arange(cells + lags + 1)
    if fixed is not None:
        spent = np.minimum(grid, fixed)
    else:
        spent = _cumulative(survives, grid)
    s = h * np.arange(lags)
    left = np.correlate(np.diff(spent), density, mode="valid")[:lags]
    known = []
    if fixed is None:
        if times.size:
            left = left + survives(at - times[None, :] + s[:, None]) @ weights
        if own:
            left = left + _own_down(rbd, node, start)(at + s)
    else:
        ends = times + fixed
        if times.size:
            # (As the curve has them, which rounding may move.)
            ends = head.exact_times[nearest(head.exact_times, ends)]
        back = _back_after(rbd, node, start) if own else None
        if back is not None:
            ends, weights = np.append(ends, back), np.append(weights, 1.0)
        on = ends >= at
        known = list(zip(weights[on], (ends - at)[on]))
        chance -= weights[on].sum()
    total = float(left[0])
    if not (total > 0.0 and chance > 0.0):
        return _Ongoing(known, [])
    return _Ongoing(known, [(chance, *tabulated(s, left / total))])


def _under_way(rbd, node, start: NodeState) -> Optional[Begun]:
    """The repair or replacement a component is in at 0 in state ``start``
    (None if it is up)."""
    if start.alive:
        return None
    planned = bool(start.maintenance)
    if planned:
        time = _Duration(rbd._preventive[node].duration, "replacement", node)
    else:
        time = _Duration(rbd.components[node].time_to_replace, "repair", node)
    since = float(start.down_for)
    left = float(time.sf(np.array([since]))[0])
    return Begun(1.0 / left, since, time, planned)


def _plan_times(
    schedule,
    horizon: float,
    on_period: bool = False,
    start: Optional[NodeState] = None,
):
    """The times a component replaced at given times is replaced at,
    and the model of the time each takes: its plan's (or a shutdown's)
    times, each its ``duration``; at several shutdowns (``shuts``), the
    starts of each in order up to the first after ``horizon`` (enough for
    the stretches that cover it), each its own shut's. ``on_period``:
    block replacement on its interval, as a plan (a unit kept in service
    at an upgrade, see ``_plan_curve``). From a ``start`` whose next
    replacements have been moved (``due_in``): those, and the calendar's
    dates after the last of them (none, if it is past the horizon)."""
    if start is not None and start.due_in is not None:
        times = moved_dates(schedule, start)
        times, last = times[times <= horizon], times[-1]
        if last <= horizon:
            T, since = float(schedule.interval), start.since_scheduled or 0.0
            k = np.arange(
                math.floor((last + since) / T) + 1,
                math.floor((horizon + since) / T) + 2,
            )
            dates = T * k - since
            times = np.concatenate((times, dates[dates > last]))
        return times, [schedule.duration] * len(times)
    if schedule.upgrade_at is not None or on_period:
        # Block replacement on its interval, up to the first time after
        # the horizon, and at the upgrade.
        T = float(schedule.interval)
        last = math.floor(max(horizon, 0.0) / T) + 1
        times = T * np.arange(1, last + 1)
        if schedule.upgrade_at is not None:
            times = np.union1d(times, [schedule.upgrade_at])
        return times, [schedule.duration] * len(times)
    if schedule.shuts is None:
        times = np.asarray(schedule.times, dtype=float)
        return times, [schedule.duration] * len(times)
    stop = max(horizon, 0.0)
    starts, models = [], []
    for shut, model in schedule.shuts:
        # Up to and including its first start after the horizon.
        own = shut.starts(np.nextafter(shut.due(stop), np.inf))
        starts.append(own)
        models.extend([model] * len(own))
    times = np.concatenate(starts)
    order = np.argsort(times, kind="stable")
    return times[order], [models[i] for i in order]


def _back_after(rbd, node, start: NodeState) -> Optional[float]:
    """When a component down at 0 is back, if that is known: what is left
    of a repair or maintenance that always takes the same time (None if it
    varies, or the component is up)."""
    if start.alive:
        return None
    fixed = _fixed_length(_down_model(rbd, node, start))
    return None if fixed is None else fixed - float(start.down_for)


def _down_model(rbd, node, start: NodeState):
    """How long what a component down at 0 is down for takes: its
    maintenance, or its repair."""
    if start.maintenance:
        return rbd._preventive[node].duration
    return rbd.components[node].time_to_replace


def _first_due(start: NodeState, age: Optional[float]) -> Optional[float]:
    """When the planned replacement at ``age`` of the unit up at 0 is due,
    from now: once it reaches that age, or when its state has it moved to
    (``due_in``); None for never."""
    if age is None or start.due_in == math.inf:
        return None
    if start.due_in is not None:
        return float(start.due_in)  # type: ignore[arg-type]
    return age - float(start.age)


def _first_unit(
    rbd, node, start: NodeState, up_life, up_splits, age, stage_model
) -> First:
    """A component's unit at 0 in state ``start`` (see
    ``_point_availability.First``): up at its age, with what is left of
    its life (the survival function ``R(a + s) / R(a)``) and its
    replacement due (``_first_due``); or down, with what is left of
    its repair or maintenance (``G(r + s) / G(r)``, after ``r`` so
    far). ``_check_state`` has checked that it can be in the state."""
    if start.alive:
        a = float(start.age)
        if start.own_life:
            # A life of its own (from a measured level, or its own model),
            # at its age within it (0 for one from now).
            if stage_model is not None:
                raise NotImplementedError(
                    f"Component {node!r} degrades through stages, which a "
                    "life of its own (a measured level, or its own model) "
                    "does not have: give its age alone."
                )
            life, at = _overrides.life_now(node, rbd.components[node], start)
            up_life, up_splits = life, point_knots(life)
            a = 0.0 if at is None else at
        survive = float(_sf_values(up_life.sf, np.array([a]))[0])
        cdf = _cdf_from(up_life, a)

        splits = np.asarray(up_splits, dtype=float) - a

        def pdf(s):
            return density(up_life, a + s) / survive

        def stages(s):
            return stage_model.stage_probabilities(a + s) / survive

        return First(
            cdf,
            splits[splits > 0.0],
            _first_due(start, age),
            stages=None if stage_model is None else stages,
            pdf=pdf,
        )
    model = _down_model(rbd, node, start)
    r = float(start.down_for)
    left = float(_sf_values(model.sf, np.array([r]))[0])
    splits = point_knots(model) - r

    def down_sf(s):
        return _sf_values(model.sf, r + s) / left

    return First(
        down_sf=Survival(down_sf, _cdf_from(model, r)),
        down_splits=splits[splits > 0.0],
        maintenance=bool(start.maintenance),
    )
