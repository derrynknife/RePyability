"""The compiled engine of ``RepairableRBD`` simulations: numba, an optional
dependency (``pip install "repyability[fast]"``).

It runs the simulations of a system whose components are plain
``NonRepairable`` units -- every model a surpyval parametric one, so that
its draws come from its own streams (see ``_streams``) -- in any structure,
with components held working or broken, antithetic pairs, common random
numbers and costs, under age and block replacement, with hidden failures
found by periodic tests, with fewer repair crews than components, with
standby groups, with Markov components, with nested RBDs, and
following the capacity of a system of up to ``MAX_TRACED`` components
(#155). Anything else (replacement on condition, maintenance groups,
imperfect repair, models whose draws cannot be streamed) runs in Python,
which ``engine="auto"`` chooses by itself.

The two engines give the same results to the last bit: the compiled loop
(``_kernel``) is the Python one over arrays, reading the same draws, and
this module adds its simulations' values to the tally's totals, which keep
them exactly, so that the order they come in does not matter (see
``_Tally``).

Only ``_kernel`` imports numba, so checking what the engine can run costs
nothing when numba is not installed.

Other packages can add compiled engines of their own (see ``engines``):
``engine="auto"`` runs the one of highest priority, numba's being 0, on
what ``unsupported`` allows: plain components. Age and block
replacement, inspections, repair crews, standby groups, Markov components,
nested RBDs and capacities are numba's own loop's (``unsupported(...,
numba=True)``), so a system with them runs on numba, not on an engine of the
interface's version.
"""

import importlib.util
import sys
import threading
import warnings
from typing import Any, Optional

import numpy as np

from repyability.rbd import _streams, engines
from repyability.utils.wrappers import outside_level

# The kinds of term of the structure (see ``modular``).
NODE_TERM, SERIES_TERM, PARALLEL_TERM = 0, 1, 2

#: The draws a run is expected to take (a little more than its events)
#: before ``engine="auto"`` runs it compiled, when the compiled loop is not
#: loaded in the process yet: about half a second of the Python loop, as
#: loading the compiled loop from numba's cache takes about a third of a
#: second. Compiling it, the first time on a machine (and after numba or
#: RePyability changes), takes minutes (about four on a 2.3 GHz core), so
#: ``"auto"`` never starts that: see ``worthwhile`` and ``warm_up``.
AUTO_DRAWS = 1_000_000
#: About the most memory a batch of simulations takes: its draws, and room
#: for its systems' changes of state.
BATCH_BYTES = 64 * 2**20
#: The most components whose capacity numba's own loop follows (the
#: components up after each change, as the bits of an integer).
MAX_TRACED = 63
#: The most simulations in a batch.
MAX_BATCH = 65536


def available() -> bool:
    """Whether numba is installed (without importing it)."""
    return importlib.util.find_spec("numba") is not None


def require() -> None:
    """Raise an ImportError unless numba is installed."""
    if not available():
        raise ImportError(
            "engine='numba' needs numba, an optional dependency: install it "
            "with pip install 'repyability[fast]'."
        )


def unsupported(
    rbd,
    plan: _streams.Plan,
    capacity,
    numba: bool = False,
    states: Optional[dict] = None,
) -> Optional[str]:
    """What in a run a compiled engine cannot simulate, or None: an engine
    of the interface's version (see engines) simulates plain
    components; with numba, numba's own loop also simulates age and
    block replacement, inspections of hidden failures, repair crews,
    standby groups, Markov components that start in a state they work in,
    nested RBDs, shelves of spares (see _unsupported_shelves) and the
    capacity of a system of up to MAX_TRACED components, from new for
    maintenance, inspections, shelves and nested RBDs (a run from the
    components' states shifts their calendars) and for a Markov component
    whose state is named."""
    from . import _shelves

    if capacity is not None:
        if not numba:
            return "capacities"
        if len(rbd.components) + sum(_state_bits(rbd).values()) > MAX_TRACED:
            return (
                f"capacities of more than {MAX_TRACED} components and "
                "Markov components' states (the states it follows are bits "
                "of 64)"
            )
    given = (states or {}).values()
    if any(kind == _streams.START for _, kind in plan.specs):
        return "components started from a state"
    if (
        numba
        and states
        and (
            rbd._preventive
            or rbd._inspection
            or _nested(rbd)
            or _shelves.of(rbd) is not None
            or any(getattr(s, "state", None) is not None for s in given)
        )
    ):
        return "components started from a state"
    return _unsupported_level(rbd, plan, numba, ())


def _nested(rbd) -> bool:
    """Whether a node of rbd is a nested RBD."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return any(
        isinstance(component, RepairableRBD)
        for component in rbd.components.values()
    )


def _state_bits(rbd) -> dict:
    """How many bits of a capacity trace's record the state of each Markov
    component whose states have capacities takes (see ``_kernel._simulate``'s
    tracing)."""
    from . import _requirements

    return {
        node: (len(levels) - 1).bit_length()
        for node, levels in _requirements._markov_levels(rbd).items()
    }


def _unsupported_level(
    rbd, plan: _streams.Plan, numba: bool, prefix: tuple
) -> Optional[str]:
    """What in rbd, the system or a nested RBD at prefix, a compiled
    engine cannot simulate (see unsupported)."""
    from repyability.non_repairable import NonRepairable
    from repyability.rbd.repairable_rbd import RepairableRBD

    from . import _crews, _demands, _duty, _shelves
    from ._covariate_schedule import scheduled
    from .markov_node import MarkovComponent
    from .modular import Decomposition

    if _shelves.of(rbd) is not None:
        reason = _unsupported_shelves(rbd, numba)
        if reason is not None:
            return reason
    if rbd._too_meshed() is not None:
        # Its structure is the graph itself (modular.GraphStructure).
        return "a structure too meshed to work out"
    if not isinstance(rbd._decomposition(), Decomposition):
        # A network's connection, searched along its links (see
        # network._Joined), has no terms to lay out.
        return "a network's connection"
    if rbd._upgrades:
        # A unit's life changes at the upgrade (the Python loop's
        # _UpgradedComponent).
        return "an upgrade"
    if rbd.ccf_groups:
        return "common-cause groups"
    if rbd._ties is not None:
        # A life that others stop, end or speed up is the Python loop's
        # alone (its _TiedLives).
        return "components whose lives depend on others"
    if _crews._crews_limited(rbd) and not numba:
        return "repair crews"
    if rbd._delays and (not numba or _crews._crews_limited(rbd)):
        # Each such repair is drawn by two streams (Spec.before), which
        # numba's loop reads as one; when its job then asks for a crew is
        # the Python loop's alone.
        return "a delay before a repair" + (
            " and repair crews" if numba else ""
        )
    if _crews._call_when(rbd):
        # The Python loop's queue has the call-out crew's rule alone.
        return "a call-out crew"
    if _crews._crews_limited(rbd) and rbd.crew_delay is not None:
        # (As it has the crews' delays and hours.)
        return "repair crews with a delay before they start"
    if _crews._crews_limited(rbd) and rbd.crew_hours is not None:
        return "repair crews with working hours"
    if rbd._standby and not numba:
        return (
            "Markov components"
            if any(a.key == "markov" for a in rbd._standby.values())
            else "standby groups"
        )
    for node, arrangement in rbd._standby.items():
        if arrangement.key == "markov":
            component = rbd.components[node]
            if component._start @ component._down > 0.0:
                # The compiled loop starts every component up.
                return "a Markov component that may start failed"
            continue
        if arrangement.rates is not None:
            # The compiled loop has standby groups' rules alone.
            return {
                "load_sharing": "load-sharing groups",
                "identical": "blocks of identical units",
            }[arrangement.key]
    if rbd._maintenance:
        return "maintenance groups"
    if rbd._shutdowns and (
        not numba
        or any(
            shut.duration > 0.0
            or shut.cost
            or not shut.periodic
            or shut.opportunistic is not None
            for shut in rbd._shutdowns.values()
        )
        or any(s.shuts is not None for s in rbd._preventive.values())
    ):
        # numba's own loop runs the tasks bound to shuts on a period that
        # take no time and cost nothing (block replacement and tests with
        # the shut's offset), which are those shuts entirely; not the
        # renewals a shut makes opportunistically, which the Python loop
        # makes at its starts, nor a block renewed at several shuts.
        return "shutdowns"
    if rbd._imperfect:
        return "imperfect repair"
    if rbd._restoring:
        return "partial restoration by preventive maintenance"
    if rbd._preventive:
        if not numba:
            return "scheduled preventive maintenance"
        reason = _unsupported_maintenance(rbd, plan, prefix)
        if reason is not None:
            return reason
    if rbd._inspection:
        if not numba:
            return "inspections"
        reason = _unsupported_inspections(rbd, plan, prefix)
        if reason is not None:
            return reason
    for name, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            if not numba:
                return "nested RBDs"
            if type(component) is not RepairableRBD:
                return f"the {type(component).__name__} of node {name!r}"
            reason = _unsupported_level(
                component, plan, numba, prefix + (name,)
            )
            if reason is not None:
                return reason
            continue
        if type(component) is MarkovComponent:
            continue  # its draws are always streamed
        if type(component) is not NonRepairable:
            return f"the {type(component).__name__} of node {name!r}"
        clocked = scheduled(component)
        if clocked is not None and not (
            numba and _duty.lives_streamed(clocked, False)
        ):
            # A life on the diagram's clock (the Python loop's
            # _ScheduledComponent): numba's loop takes a duty plan's that
            # draws its lives in operating time (see _kernel._operating).
            if isinstance(clocked, _demands.DemandTimesLife):
                return f"the demand times of node {name!r}"
            if isinstance(clocked, _demands.LifeWithPlannedDemands):
                return f"the demands beside the life of node {name!r}"
            what = (
                "covariate schedule"
                if clocked.lead.endswith("covariate schedule")
                else "duty plan that changes over time"
            )
            return f"the {what} of node {name!r}"
        if not _streamed(prefix + (name,), plan, rbd._standby.get(name)):
            return (
                f"the models of node {name!r} (their draws cannot be "
                "streamed)"
            )
    return None


def _unsupported_shelves(rbd, numba: bool) -> Optional[str]:
    """What in a run's shelves of spares numba's loop cannot simulate: it
    takes the system's own units, whose failures are seen, with a crew for
    each repair, and no emergency orders."""
    from . import _crews, _shelves

    drawn = _shelves.of(rbd)
    assert drawn is not None
    if not numba:
        return "a shelf of spares"
    if any(node not in rbd.components for node in drawn.of):
        return "a shelf of spares that a sub-system draws on"
    if any(node in rbd._standby for node in drawn.of):
        return "a shelf of spares that a standby group draws on"
    if any(node in rbd._inspection for node in drawn.of):
        return "a shelf of spares and tests of hidden failures"
    if _crews._crews_limited(rbd):
        return "a shelf of spares and repair crews"
    if any(s.emergency_time < np.inf for s in drawn.shelves.values()):
        return "a shelf of spares with emergency orders"
    return None


def _unsupported_maintenance(
    rbd, plan: _streams.Plan, prefix: tuple = ()
) -> Optional[str]:
    """What in a run's preventive maintenance numba's loop cannot simulate:
    replacement at the times of a plan (a ``"replace_at"``), on condition
    or on a calendar policy, and a maintenance
    time whose draws cannot be
    streamed. (A component whose own draws cannot be is refused for that,
    and every drawn cost is streamed.)"""
    for node, schedule in rbd._preventive.items():
        if schedule.plan is not None:
            return "replacement at the times of a plan"
        if schedule.policy == "condition":
            return "replacement on condition"
        if schedule.policy == "calendar":
            return "replacement on a calendar policy"
        path = prefix + (node,)
        if (
            schedule.duration is not None
            and _streamed(path, plan)
            and (path, _streams.DURATION) not in plan.specs
        ):
            return (
                f"the maintenance time of node {node!r} (its draws cannot "
                "be streamed)"
            )
    return None


def _unsupported_inspections(
    rbd, plan: _streams.Plan, prefix: tuple = ()
) -> Optional[str]:
    """What in a run's inspections numba's loop cannot simulate: a test
    time whose draws cannot be streamed."""
    for node, inspection in rbd._inspection.items():
        path = prefix + (node,)
        if (
            inspection.duration is not None
            and _streamed(path, plan)
            and (path, _streams.DURATION) not in plan.specs
        ):
            return (
                f"the test time of node {node!r} (its draws cannot be "
                "streamed)"
            )
    return None


def _streamed(path: tuple, plan: _streams.Plan, standby=None) -> bool:
    """Whether the component at path has its lives and repairs
    streamed: a standby group's, its units' (standby, its
    arrangement)."""
    paths: list = (
        [path]
        if standby is None
        else [path + (unit,) for unit in range(standby.units)]
    )
    return all(
        (place, kind) in plan.specs
        for place in paths
        for kind in (_streams.FAILURE, _streams.REPAIR)
    )


def compiled() -> bool:
    """Whether the compiled loop is ready in this process."""
    kernel = sys.modules.get("repyability.rbd._kernel")
    return kernel is not None and kernel.used()


def cached() -> bool:
    """Whether numba's cache on disk holds the compiled loop (see
    ``_kernel.cached``, which imports numba)."""
    from repyability.rbd import _kernel

    return _kernel.cached()


#: Whether ``engine="auto"`` has said, in this process, that it keeps to
#: Python until the loop is compiled (see ``_not_compiled``).
_warned = False
_warning = threading.Lock()


def _not_compiled() -> None:
    """Warn, once in a process, that ``engine="auto"`` keeps a run long
    enough for the compiled loop in Python because the loop is not
    compiled on this machine yet, and how to compile it."""
    global _warned
    # (Runs on threads take turns only once they simulate: one says it.)
    with _warning:
        if _warned:
            return
        _warned = True
    warnings.warn(
        "numba is installed, but the compiled simulation loop is not in "
        "its cache yet, and compiling it takes a few minutes: "
        "engine='auto' runs these simulations in Python, with the same "
        "results. Compile it once ahead of time with "
        "repyability.warm_up() (or python -c 'import repyability; "
        "repyability.warm_up()'), or ask for it with engine='numba'.",
        RuntimeWarning,
        stacklevel=outside_level(),
    )


def warm_up() -> None:
    """See ``repyability.warm_up``."""
    import surpyval as surv

    from repyability.rbd.repairable_rbd import RepairableRBD

    require()
    unit = {
        "reliability": surv.Weibull.from_params([10.0, 1.5]),
        "repairability": surv.Exponential.from_params([1.0]),
    }
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
        capacity={"a": 1.0, "b": 1.0},
    )
    # The loop itself and what follows the capacity its records give,
    # then what makes histories of them: every function numba compiles
    # for a run.
    rbd.availability(20.0, mc_samples=2, seed=0, engine="numba")
    rbd.simulate_timelines(20.0, mc_samples=2, seed=0, engine="numba")


def preferred(numba_only: bool = False) -> Optional[str]:
    """The compiled engine ``engine="auto"`` runs: the usable engine of the
    highest priority among those other packages add (see ``engines``) and
    numba (priority 0), or None. With ``numba_only``, numba if installed
    (for a run only its own loop simulates; see ``unsupported``)."""
    if not numba_only:
        for engine in engines.by_priority(minimum=1):
            return engine.name
    if available():
        return "numba"
    if not numba_only:
        for engine in engines.by_priority():
            return engine.name
    return None


def choice(
    rbd, plan: _streams.Plan, capacity, states: Optional[dict] = None
) -> tuple:
    """The compiled engine ``engine="auto"`` would run a run on (see
    ``preferred``), or None, and what keeps it in Python (None if
    nothing does): an engine of the interface's version where it can
    simulate the run, else numba's own loop where it can."""
    reason = unsupported(rbd, plan, capacity)
    if reason is None:
        return preferred(), None
    reason = unsupported(rbd, plan, capacity, numba=True, states=states)
    if reason is None:
        return preferred(numba_only=True), None
    return None, reason


def worthwhile(
    plan: _streams.Plan, N: int, name: Optional[str] = None
) -> bool:
    """Whether ``engine="auto"`` runs ``N`` simulations of ``plan``
    compiled, on ``name`` (by default the preferred engine): when it is
    installed and its loop is ready, or the run is long enough to pay for
    loading it. numba's own loop is loaded only from numba's cache on
    disk: where it is not compiled yet, which takes minutes, the run
    stays in Python and a warning says so, once (see ``_not_compiled``;
    ``engine="numba"`` compiles it, as ``warm_up`` does)."""
    name = preferred() if name is None else name
    if name is None:
        return False
    draws = N * sum(
        spec.rows
        for spec in plan.specs.values()
        if spec.kind in (_streams.FAILURE, _streams.REPAIR)
    )
    if name != "numba":
        return bool(engines.registered()[name].worthwhile(draws))
    if compiled():
        return True
    if draws < AUTO_DRAWS:
        return False
    if cached():
        return True
    _not_compiled()
    return False


def ready(name: str, auto: bool) -> str:
    """The engine to run, once loaded: ``name`` itself or, when
    ``engine="auto"`` chose an engine another package adds and it cannot
    load, the next one (with a warning). Asked for outright, its error is
    raised."""
    engine = engines.get(name)
    if engine is None:
        return name
    try:
        engines.load(engine)
    except ImportError as error:
        if not auto:
            raise
        fallback = preferred() or "python"
        warnings.warn(
            f"The {name!r} simulation engine could not be loaded, so the "
            f"simulations run on {fallback!r}:\n{error}",
            RuntimeWarning,
            stacklevel=outside_level(),
        )
        return ready(fallback, auto)
    return name


def _continued(total, values: np.ndarray):
    """``total`` with each of ``values`` added: exactly, for an
    ``ExactSum``, as the tally keeps its totals (#151); for a float, in
    turn, rounding after each, as ``+=`` in a loop would."""
    from repyability.rbd._exact import ExactSum

    if isinstance(total, ExactSum):
        return total.add(values)
    return float(np.cumsum(np.concatenate(([total], values)))[-1])


class _System:
    """A run's system as arrays for the compiled loop: the components'
    streams and initial states, the charges, and the structure function."""

    def __init__(self, rbd, plan, working, broken, method: str):
        from repyability.rbd._tally import _CATEGORIES
        from repyability.rbd.repairable_rbd import RepairableRBD

        from . import _crews, _duty, _unplanned

        nodes = list(rbd.components)
        index = {node: c for c, node in enumerate(nodes)}
        n = len(nodes)
        working, broken = set(working), set(broken)
        #: The streams the loop reads, in the order of its stream numbers.
        self.specs: list = []
        numbers: dict = {}

        def stream(name) -> int:
            if name not in numbers:
                numbers[name] = len(self.specs)
                self.specs.append(plan.specs[name])
            return numbers[name]

        # Every level's components (#155): the system's own first, then
        # each nested RBD's, a level each, in the order they are found
        # (outer before inner); with each component's RBD, name, path (its
        # streams' place) and level, and each nested node's level.
        level_rbds = [rbd]
        level_paths: list = [()]
        everything: list = []
        child_of: dict = {}
        level = 0
        while level < len(level_rbds):
            here, prefix = level_rbds[level], level_paths[level]
            for name, component in here.components.items():
                c = len(everything)
                everything.append((here, name, prefix + (name,), level))
                held = level == 0 and (name in working or name in broken)
                if isinstance(component, RepairableRBD) and not held:
                    child_of[c] = len(level_rbds)
                    level_rbds.append(component)
                    level_paths.append(prefix + (name,))
            level += 1
        n_all = len(everything)
        levels = len(level_rbds)
        level_start = np.zeros(levels, np.int64)
        level_stop = np.zeros(levels, np.int64)
        level_of = np.array([entry[3] for entry in everything], np.int64)
        for c in range(n_all - 1, -1, -1):
            level_start[level_of[c]] = c
        for c in range(n_all):
            level_stop[level_of[c]] = c + 1
        child_level = np.full(n_all, -1, np.int64)
        for c, child in child_of.items():
            child_level[c] = child

        start = np.ones(n_all, np.int8)
        active = np.ones(n_all, np.int8)
        fail = np.zeros(n_all, np.int64)
        repair = np.zeros(n_all, np.int64)
        for c, (here, name, path, _) in enumerate(everything):
            if c < n and name in broken:
                start[c] = 0
                active[c] = 0
            elif c < n and name in working:
                active[c] = 0
            elif c not in child_of and name not in here._standby:
                fail[c] = stream((path, _streams.FAILURE))
                repair[c] = stream((path, _streams.REPAIR))
        #: Each standby group (#155): its node, its units (from the first's
        #: number, in all the groups' units), how many operate, the dormant
        #: rate and the switches' chance and stream (-1 for none drawn);
        #: and each unit's streams of lives and repairs, and its group.
        chains = _chains(rbd, everything, active, stream)
        group_of = np.full(n_all, -1, np.int64)
        groups: list = []
        units: list = []
        for c, (here, name, path, _) in enumerate(everything):
            arrangement = here._standby.get(name)
            if arrangement is None or not active[c] or chains[0][c, 0] >= 0:
                continue
            group_of[c] = len(groups)
            p = float(arrangement.switching_probability)
            groups.append(
                (
                    c,
                    len(units),
                    arrangement.units,
                    arrangement.k,
                    float(arrangement.dormancy_factor),
                    p,
                    (stream((path, _streams.SWITCH)) if 0.0 < p < 1.0 else -1),
                )
            )
            for unit in range(arrangement.units):
                units.append(
                    (
                        stream((path + (unit,), _streams.FAILURE)),
                        stream((path + (unit,), _streams.REPAIR)),
                        len(groups) - 1,
                    )
                )
        group_node, group_first, group_count, group_k = (
            np.array([group[i] for group in groups], np.int64)
            for i in range(4)
        )
        group_dormancy, group_switching = (
            np.array([group[i] for group in groups], float) for i in (4, 5)
        )
        group_switch = np.array([group[6] for group in groups], np.int64)
        unit_fail, unit_repair, unit_group = (
            np.array([unit[i] for unit in units], np.int64) for i in range(3)
        )

        # What each failure charges: a node's charge slots, in the order the
        # Python loop pays them (a nested RBD's own costs are not counted).
        self.costed = list(rbd.costs)
        cost_index = np.zeros(n, np.int64)
        slot_start = np.zeros(n, np.int64)
        slot_end = np.zeros(n, np.int64)
        categories: list = []
        streams: list = []
        amounts: list = []
        has_rate = np.zeros(n, np.int8)
        rate = np.zeros(n)
        for c, node in enumerate(nodes):
            node_costs = rbd.costs.get(node)
            slot_start[c] = len(categories)
            if node_costs is not None:
                cost_index[c] = self.costed.index(node)
                for key in rbd.PER_FAILURE_COST_KEYS:
                    if key not in node_costs:
                        continue
                    cost = node_costs[key]
                    categories.append(
                        _CATEGORIES.index(key.removesuffix("_cost"))
                    )
                    if isinstance(cost, float):
                        streams.append(-1)
                        amounts.append(cost)
                    else:
                        kind = _streams.COST_KINDS[key]
                        streams.append(stream(((node,), kind)))
                        amounts.append(0.0)
                if "downtime_cost" in node_costs:
                    has_rate[c] = 1
                    rate[c] = node_costs["downtime_cost"]
            slot_end[c] = len(categories)
        self.has_costs = bool(rbd.has_costs)

        def charge_of(c, key):
            """A charge (-2 for none, -1 for a fixed amount, else its
            stream) and its fixed amount: the system's own components'
            only."""
            cost = rbd.costs.get(nodes[c], {}).get(key) if c < n else None
            if cost is None:
                return -2, 0.0
            if isinstance(cost, float):
                return -1, cost
            return stream(((nodes[c],), _streams.COST_KINDS[key])), 0.0

        #: Each component's preventive maintenance (#155), for numba's own
        #: loop: its policy (0 none, 1 age, 2 block), its interval, the
        #: stream of its maintenance times (-1 for maintenance in zero
        #: time), and its preventive charge (the stream of its amounts, -1
        #: for a fixed amount, -2 for none) and fixed amount. An engine of
        #: the interface's version is given no system with any (see
        #: ``unsupported``).
        policy = np.zeros(n_all, np.int8)
        interval = np.zeros(n_all)
        # The time of a block's first replacement on a shutdown's calendar
        # (then every interval: see _Preventive.due), -1 for one on the
        # multiples of its interval.
        phase = np.full(n_all, -1.0)
        duration = np.full(n_all, -1, np.int64)
        charge = np.full(n_all, -2, np.int64)
        amount = np.zeros(n_all)
        for c, (here, name, path, _) in enumerate(everything):
            schedule = here._preventive.get(name)
            if schedule is None or not active[c]:
                continue
            policy[c] = 1 if schedule.policy == "age" else 2
            interval[c] = float(schedule.interval)
            if schedule.shutdown is not None or schedule.offset:
                phase[c] = float(schedule.offset)
            if schedule.duration is not None:
                duration[c] = stream((path, _streams.DURATION))
            charge[c], amount[c] = charge_of(c, "preventive_cost")
        #: Each component's inspections of its hidden failures (#155):
        #: their interval (0 for none), offset, coverage, whether a test can
        #: miss a failure and the tests from one full test to the next, the
        #: streams of the test times (-1 for tests in zero time) and of the
        #: uniforms that decide whether a test finds a failure, and the
        #: inspection charge (as the preventive one).
        tested = np.zeros(n_all)
        offset = np.zeros(n_all)
        coverage = np.ones(n_all)
        partial = np.zeros(n_all, np.int8)
        per_full = np.ones(n_all, np.int64)
        test_time = np.full(n_all, -1, np.int64)
        test_draw = np.full(n_all, -1, np.int64)
        test_charge = np.full(n_all, -2, np.int64)
        test_amount = np.zeros(n_all)
        for c, (here, name, path, _) in enumerate(everything):
            inspection = here._inspection.get(name)
            if inspection is None or not active[c]:
                continue
            tested[c] = float(inspection.interval)
            offset[c] = float(inspection.offset)
            coverage[c] = float(inspection.coverage)
            partial[c] = int(inspection.partial)
            per_full[c] = inspection.per_full_test
            if inspection.duration is not None:
                test_time[c] = stream((path, _streams.DURATION))
            if inspection.partial:
                test_draw[c] = stream((path, _streams.TEST))
            test_charge[c], test_amount[c] = charge_of(c, "inspection_cost")
        #: Each level's repair crews when there are fewer than its
        #: components (-1 otherwise: no job waits), and each component's
        #: (and standby unit's) rank in their queue (its priority, negated:
        #: the lowest rank first).
        level_crews = np.array(
            [
                here.repair_crews if _crews._crews_limited(here) else -1
                for here in level_rbds
            ],
            np.int64,
        )
        rank = np.array(
            [-here._priority.get(name, 0.0) for here, name, _, _ in everything]
            + [
                -everything[group_node[g]][0]._priority.get(
                    everything[group_node[g]][1], 0.0
                )
                for g in unit_group
            ]
        )
        #: The nested RBDs, innermost first, the order they start in.
        level_order = np.arange(levels - 1, 0, -1, dtype=np.int64)
        #: Every level's structure (the system's, then each nested RBD's).
        structures = [_structure(rbd, index)] + [
            _structure(
                level_rbds[level],
                {
                    name: int(level_start[level]) + c
                    for c, name in enumerate(level_rbds[level].components)
                },
            )
            for level in range(1, levels)
        ]
        #: Planned against unplanned downtime (see ``_unplanned``): whether
        #: the run follows it (a diagram that takes planned outages), each
        #: level that is followed for its parent, and every level's
        #: structure on the components that have not failed, kept as
        #: ``kept`` is (all of them sound at the start, from new).
        self.split = _unplanned.takes_planned_outages(rbd)
        tracking = np.array(
            [_unplanned.takes_planned_outages(here) for here in level_rbds],
            np.int8,
        )
        kept_f = _kept(structures, start)
        #: Each component's duty plan that changes over time (a
        #: ``_duty.PlannedLife``, -1 for none; see ``_kernel._operating``):
        #: its lives, its standby units' and, where counted in operating
        #: time, its tasks (1) and tests (2) go through it.
        plan_of = np.full(n_all, -1, np.int64)
        clocked = np.zeros(n_all, np.int8)
        plans: dict = {}
        for c, (here, name, _, _) in enumerate(everything):
            life = _duty.planned_life(here, name)
            if life is None or not active[c]:
                continue
            plan_of[c] = plans.setdefault(id(life), (len(plans), life))[0]
            task = here._preventive.get(name)
            tests = here._inspection.get(name)
            clocked[c] = (task is not None and task.clock is not None) + 2 * (
                tests is not None and tests.clock is not None
            )
        knots = [
            life for _, life in sorted(plans.values(), key=lambda x: x[0])
        ]
        plan_size = np.array([life._times.size for life in knots], np.int64)
        plan_first = np.concatenate(([0], np.cumsum(plan_size)[:-1])).astype(
            np.int64
        )

        def joined(field) -> np.ndarray:
            return np.concatenate(
                [np.asarray(getattr(life, field), float) for life in knots]
                or [np.zeros(0)]
            )

        #: Everything numba's own loop simulates besides plain components
        #: (see ``_kernel._simulate``).
        self.upkeep = (
            policy,
            interval,
            duration,
            charge,
            amount,
            tested,
            offset,
            coverage,
            partial,
            per_full,
            test_time,
            test_draw,
            test_charge,
            test_amount,
            level_crews,
            rank,
            group_of,
            group_node,
            group_first,
            group_count,
            group_k,
            group_dormancy,
            group_switching,
            group_switch,
            unit_fail,
            unit_repair,
            unit_group,
            child_level,
            level_of,
            level_start,
            level_stop,
            level_order,
            phase,
            int(self.split),
            tracking,
            kept_f,
            plan_of,
            clocked,
            plan_first,
            plan_size,
            joined("_times"),
            joined("_shares"),
            joined("_hours"),
            np.array([life._hours_a_unit for life in knots], float),
            chains,
            _shelved(rbd, index, n_all),
        )
        initial_up = rbd.is_system_working(
            {node: bool(start[c]) for c, node in enumerate(nodes)}, method
        )
        #: The system's structure function, and every level's laid out to
        #: be kept up to date as components change (#255).
        self.structure = structures[0]
        self.kept = _kept(structures, start)
        self.system = (
            start,
            active,
            fail,
            repair,
            slot_start,
            slot_end,
            np.array(categories, np.int64),
            np.array(streams, np.int64),
            np.array(amounts, float),
            cost_index,
            has_rate,
            rate,
            int(self.has_costs),
            float(rbd.downtime_cost_rate) if self.has_costs else 0.0,
            int(bool(initial_up)),
        )
        self.n = n
        # Room for a simulation's system changes: two for each failure it
        # is expected to have (a failure and the restoration after it), and
        # for each maintenance or test that takes time (and two for each of a
        # Markov component's moves, which its capacity's trace takes one
        # each of).
        self.room = (
            2
            * sum(
                (
                    int(plan.specs[(path, _streams.SOJOURN)].rows)
                    if chains[0][c, 0] >= 0
                    else (
                        int(plan.specs[(path, _streams.FAILURE)].rows)
                        if group_of[c] < 0
                        else sum(
                            int(
                                plan.specs[
                                    (path + (unit,), _streams.FAILURE)
                                ].rows
                            )
                            for unit in range(here._standby[name].units)
                        )
                    )
                )
                + (
                    int(plan.specs[(path, _streams.DURATION)].rows)
                    if duration[c] >= 0 or test_time[c] >= 0
                    else 0
                )
                for c, (here, name, path, _) in enumerate(everything)
                if active[c] and c not in child_of
            )
            + 2
        )


def _chains(rbd, everything: list, active, stream) -> tuple:
    """The Markov components for numba's own loop (see
    ``_kernel._next_move``), as ``_events._MarkovUnit`` has them. A row a
    component (its first column -1 for one of another kind): its first
    state's place among all the states, the streams of its times in each
    state, its moves and its state at 0 (-1 for a sure one), the states it
    may start in, as moves (from, to), and the lowest of its state's bits in
    the capacity trace (-1 for one with no capacity by state). A row a state:
    its moves (from, to), and whether the component works in it. Each state's
    rate out; and each move's state, and the shares of the moves up to it."""
    from ._events import _shares

    rows = np.full((len(everything), 7), -1, np.int64)
    states: list = []
    out: list = []
    targets: list = []
    shares: list = []

    def moves(first: int, weights) -> tuple:
        """The moves to the states of ``weights`` above 0, and where they
        are."""
        to = [j for j, weight in enumerate(weights) if weight > 0.0]
        begin = len(targets)
        targets.extend(first + j for j in to)
        shares.extend(_shares([float(weights[j]) for j in to]))
        return begin, len(targets)

    bits = _state_bits(rbd)
    free = len(rbd.components)
    for c, (here, name, path, level) in enumerate(everything):
        arrangement = here._standby.get(name)
        if arrangement is None or arrangement.key != "markov" or not active[c]:
            continue
        component = here.components[name]
        first = len(states)
        begin, stop = moves(first, component._start)
        shift = -1
        if level == 0 and name in bits:
            shift = free
            free += bits[name]
        rows[c] = (
            first,
            stream((path, _streams.SOJOURN)),
            stream((path, _streams.MOVE)),
            (
                stream((path, _streams.MARKOV_START))
                if stop - begin > 1
                else -1
            ),
            begin,
            stop,
            shift,
        )
        for i, rates in enumerate(component._between):
            states.append((*moves(first, rates), int(component._up[i])))
            out.append(-float(component._generator[i, i]))
    return (
        rows,
        np.array(states, np.int64).reshape(-1, 3),
        np.array(out, float),
        np.array(targets, np.int64),
        np.array(shares, float),
    )


def _shelved(rbd, index: dict, n_all: int) -> tuple:
    """The system's shelves of spares, for the loop (see ``_kernel._take``):
    the one each component draws on (-1 for none), and each one's stock, lead
    time and first place among the orders."""
    from . import _shelves

    drawn = _shelves.of(rbd) or _shelves.Shelves({}, {})
    names = {name: k for k, name in enumerate(drawn.shelves)}
    of = np.full(n_all, -1, np.int64)
    for node, name in drawn.of.items():
        of[index[node]] = names[name]
    stock = np.array([s.stock for s in drawn.shelves.values()], np.int64)
    lead = np.array([s.lead_time for s in drawn.shelves.values()], float)
    return of, stock, lead, np.cumsum(stock) - stock


def _structure(rbd, index: dict) -> tuple:
    """The structure function as arrays: the decomposition's terms (see
    ``modular``), each module's members, and the core's path sets."""
    from repyability.rbd.modular import KOON, NODE

    decomposition = rbd._decomposition()
    terms = decomposition.terms
    child_start, child_end, children = _csr(
        [() if term[0] == NODE else term[1] for term in terms]
    )
    core_start, core_end, core_members = _csr(
        [] if decomposition.root is not None else decomposition.core or []
    )
    return (
        np.array([term[0] for term in terms], np.int64),
        np.array(
            [term[2] if term[0] == KOON else 0 for term in terms], np.int64
        ),
        np.array(
            [index[term[1]] if term[0] == NODE else -1 for term in terms],
            np.int64,
        ),
        child_start,
        child_end,
        children,
        -1 if decomposition.root is None else int(decomposition.root),
        int(bool(decomposition.always_works)),
        core_start,
        core_end,
        core_members,
    )


def _kept(structures: list, start: np.ndarray) -> tuple:
    """Every level's structure (``_structure``'s, the system's and then
    each nested RBD's, its nodes numbered among all the levels'
    components) laid out as one, for the compiled loop to keep whether
    each level works up to date as components change, rather than work it
    out at each event: each term's kind, what it needs of its members (all
    of them in series, ``k`` in a vote) and its parent; the terms each
    component stands for (a repeated node, more than one); the core's path
    sets each top term is in, and each path set's level; each level's
    root term (-1 for a core of path sets) and whether it always works;
    and, with the components as they ``start``, each term's state, how
    many of its members work, how many members of each path set are down,
    and how many of each level's path sets work."""
    levels = len(structures)
    kinds, ks, nodes, members_of = [], [], [], []
    roots = np.full(levels, -1, np.int64)
    always = np.zeros(levels, np.int8)
    paths: list = []
    path_level: list = []
    offset = 0
    for level, structure in enumerate(structures):
        (
            kind,
            k,
            node,
            child_start,
            child_end,
            children,
            root,
            whole,
            core_start,
            core_end,
            core_members,
        ) = structure
        kinds.append(kind)
        ks.append(k)
        nodes.append(node)
        members_of += [
            children[child_start[i] : child_end[i]] + offset
            for i in range(kind.size)
        ]
        if root >= 0:
            roots[level] = root + offset
        always[level] = whole
        for p in range(core_start.size):
            paths.append(core_members[core_start[p] : core_end[p]] + offset)
            path_level.append(level)
        offset += kind.size
    kind = np.concatenate(kinds)
    k = np.concatenate(ks)
    node = np.concatenate(nodes)
    terms = kind.size
    parent = np.full(terms, -1, np.int32)
    need = np.zeros(terms, np.int32)
    value = np.zeros(terms, np.int8)
    count = np.zeros(terms, np.int32)
    owners: list = [[] for _ in range(start.size)]
    for i in range(terms):
        members = members_of[i]
        parent[members] = i
        if kind[i] == NODE_TERM:
            owners[node[i]].append(i)
            value[i] = start[node[i]]
            continue
        need[i] = members.size if kind[i] == SERIES_TERM else k[i]
        count[i] = int(np.count_nonzero(value[members]))
        if kind[i] == PARALLEL_TERM:
            value[i] = count[i] > 0
        else:
            value[i] = count[i] >= need[i]
    belongs: list = [[] for _ in range(terms)]
    for p, members in enumerate(paths):
        for member in members:
            belongs[member].append(p)
    down = np.array(
        [np.count_nonzero(value[members] == 0) for members in paths],
        np.int32,
    )
    level_of_path = np.array(path_level, np.int32)
    node_term_start, node_term_end, node_terms = _csr(owners)
    term_path_start, term_path_end, term_paths = _csr(belongs)
    return (
        kind.astype(np.int8),
        need,
        parent,
        node_term_start.astype(np.int32),
        node_term_end.astype(np.int32),
        node_terms.astype(np.int32),
        term_path_start.astype(np.int32),
        term_path_end.astype(np.int32),
        term_paths.astype(np.int32),
        level_of_path,
        roots,
        always,
        value,
        count,
        down,
        np.bincount(level_of_path[down == 0], minlength=levels).astype(
            np.int64
        ),
    )


def _csr(groups) -> tuple:
    """Groups of numbers as starts, ends and the numbers one after
    another."""
    sizes = np.array([len(group) for group in groups], np.int64)
    ends = np.cumsum(sizes)
    members = [member for group in groups for member in group]
    return ends - sizes, ends, np.array(members, np.int64)


class _Store:
    """The blocks of a run's streams (see ``_streams.Block``), made as
    batches of simulations reach them and dropped once passed."""

    def __init__(self, plan: _streams.Plan, specs: list, pool=None):
        self._plan = plan
        self._specs = specs
        self.columns = np.array([plan.columns(s) for s in specs], np.int64)
        self._blocks: dict = {}
        # Threads to make blocks on (numpy's maths runs without the GIL):
        # each block depends only on its stream and position, so the
        # order they are made in does not matter.
        self._pool = pool

    def arrays(self, first: int, stop: int) -> tuple:
        """Every stream's draws for simulations ``first`` to ``stop``: the
        blocks' values (to be laid one after another), each block's start
        among them and its rows, each stream's first block, and its
        blocks' columns."""
        if not self._specs:
            return (
                [],
                np.zeros((0, 1), np.int64),
                np.zeros((0, 1), np.int64),
                np.zeros(0, np.int64),
                self.columns,
            )
        first_block = first // self.columns
        last_block = (stop - 1) // self.columns
        width = int(np.max(last_block - first_block)) + 1
        offsets = np.zeros((len(self._specs), width), np.int64)
        rows = np.zeros((len(self._specs), width), np.int64)
        missing = [
            (s, index)
            for s in range(len(self._specs))
            for index in range(int(first_block[s]), int(last_block[s]) + 1)
            if (s, index) not in self._blocks
        ]
        made = (
            map(self._make, missing)
            if self._pool is None or len(missing) < 2
            else self._pool.map(self._make, missing)
        )
        self._blocks.update(zip(missing, made))
        parts, position = [], 0
        for s in range(len(self._specs)):
            for j, index in enumerate(
                range(int(first_block[s]), int(last_block[s]) + 1)
            ):
                block = self._blocks[(s, index)]
                offsets[s, j] = position
                rows[s, j] = block.values.shape[1]
                parts.append(block.values.ravel())
                position += block.values.size
        return (
            parts,
            offsets,
            rows,
            first_block.astype(np.int64),
            self.columns,
        )

    def _make(self, key: tuple) -> _streams.Block:
        s, index = key
        return self._plan.block(self._specs[s], index)

    def extend(self, s: int, index: int) -> None:
        """Another chunk of rows for block ``index`` of stream ``s``."""
        self._blocks[(s, index)].extend()

    def drop(self, stop: int) -> None:
        """Forget the blocks only simulations before ``stop`` draw from."""
        for key in [
            key
            for key in self._blocks
            if (key[1] + 1) * self.columns[key[0]] <= stop
        ]:
            del self._blocks[key]


class Runner:
    """Runs a run's simulations compiled, a batch at a time, and adds them
    to the tally in order (see ``RepairableRBD._run``). With ``capacity``
    (the run's ``_CapacityRecorder``; numba's own loop only), it follows
    the system's capacity too (see ``_capacity_into``). For a tally that
    keeps histories (numba's own loop only), the loop records each
    simulation's, and the tally keeps them in place of the totals (see
    ``_timeline_runs.Records``)."""

    def __init__(
        self,
        rbd,
        plan,
        tally,
        progress,
        working,
        broken,
        method,
        jobs,
        capacity=None,
    ):
        from repyability.rbd import _kernel, _shelves

        self._kernel = _kernel
        self._capacity = capacity
        self._rbd = rbd
        self._nodes = list(rbd.components)
        #: The capacity states met so far, by the components up in them as
        #: bits: their indices into ``_table`` (see ``_kernel.
        #: trace_capacity``), and the table's columns; and the capacity
        #: levels met, by their indices in the table.
        self._states: dict = {}
        self._columns: list = [[], [], [], [], [], [], []]
        self._table: Optional[tuple] = None
        self._levels: dict = {}
        self._tally = tally
        self._progress = progress
        self._t = float(tally.t_simulation)
        self._model = _System(rbd, plan, working, broken, method)
        #: Room for each simulation's components' changes, recording them
        #: (see ``_kernel._simulate``): at first, as many as the system's
        #: room expects (two for each failure), and twice as many each time
        #: a simulation runs out.
        self._recording = tally.histories is not None
        self._records = self._model.room if self._recording else 0
        #: Room for each simulation's demands on the shelves of spares, as
        #: many at first as the system's room expects.
        self._shelves = _shelves.of(rbd)
        self._used = 0 if self._shelves is None else self._model.room
        self._threads = _kernel.threads(jobs)
        # The threads that draw the numbers and run the simulations (the
        # compiled loop releases the GIL).
        self._pool: Any = None
        if self._threads > 1:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(self._threads)
        self._store = _Store(plan, self._model.specs, self._pool)
        rows = sum(spec.rows for spec in self._model.specs)
        # The draws, the system's changes and, following the capacity, each
        # component's change; recording, each component's change (its
        # time, which and whether planned), the cause of each of the
        # system's, and the components' states at 0.
        room = (9 + (16 if capacity is not None else 0)) * self._model.room
        if self._recording:
            room += 13 * (self._records + self._model.room) + self._model.n
        room += 12 * self._used
        size = BATCH_BYTES // (8 * rows + room)
        widest = int(np.max(self._store.columns, initial=1))
        if size >= widest:
            size -= size % widest
        self._batch = int(max(1, min(size, MAX_BATCH)))
        # Buffers reused from batch to batch: fresh memory costs page faults.
        self._out: Optional[tuple] = None
        self._flat = np.empty(0)

    def __call__(self, start: int, stop: int) -> None:
        """Simulations ``start`` to ``stop``."""
        for first in range(start, stop, self._batch):
            self._run_batch(first, min(first + self._batch, stop))

    def _outputs(self, size: int) -> tuple:
        """The output arrays of a batch of ``size`` simulations (each
        simulation's row is written whole by the loop)."""
        from repyability.rbd._tally import _CATEGORIES

        model = self._model
        out = self._out
        records = self._records
        if (
            out is None
            or out[5].shape[1] != model.room
            or out[17].shape[1] != records
            or out[25].shape[1] != self._used
        ):
            batch, n, room = self._batch, model.n, model.room
            traced = room if self._capacity is not None else 0
            caused = room if self._recording else 0
            out = self._out = (
                np.empty(batch),
                np.empty((batch, n, 3)),
                np.empty((batch, 4, n), np.int64),
                np.empty((batch, 3), np.int64),
                np.empty(batch, np.int64),
                np.empty((batch, room)),
                np.empty((batch, room), np.int8),
                np.empty(batch),
                np.empty((batch, len(_CATEGORIES))),
                np.empty((batch, max(len(model.costed), 1))),
                np.empty(batch, np.int64),
                np.empty(batch, np.int64),
                np.empty(batch, np.int64),
                np.empty((batch, traced)),
                np.empty((batch, traced), np.int64),
                np.empty((batch, n if self._recording else 0), np.int8),
                np.empty(batch, np.int64),
                np.empty((batch, records)),
                np.empty((batch, records), np.int32),
                np.empty((batch, records), np.int8),
                np.empty((batch, caused), np.int32),
                np.empty((batch, caused), np.int64),
                np.empty((batch, caused), np.int8),
                np.empty(batch),
                np.empty(batch, np.int64),
                np.empty((batch, self._used)),
                np.empty((batch, self._used), np.int32),
            )
        return tuple(array[:size] for array in out)

    def _run_batch(self, first: int, stop: int) -> None:
        size = stop - first
        todo = np.arange(first, stop, dtype=np.int64)
        while True:
            out = self._outputs(size)
            short = self._simulate(todo, first, stop, out)
            if not short:
                break
            # A simulation outgrew its room for system changes (or, recording,
            # for its components'): make more, and run the whole batch again
            # (it is rare).
            if "room" in short:
                self._model.room *= 2
            if "records" in short:
                self._records *= 2
            if "used" in short:
                self._used *= 2
        self._add(out, size)
        self._store.drop(stop)
        self._progress.update(size)

    def _simulate(self, todo, first: int, stop: int, out) -> set:
        """Run ``todo`` into ``out``, giving streams more rows until every
        simulation has its draws: what a simulation ran out of room for,
        ``"room"`` for the system's changes of state and ``"records"`` for
        the components' (recording), ``"used"`` for the demands on the
        shelves of spares, or nothing."""
        kernel = self._kernel
        status = out[10]
        while todo.size:
            draws = self._draws(first, stop)
            if self._threads > 1:
                kernel.run_parallel(
                    self._pool,
                    todo,
                    first,
                    self._t,
                    self._model.system,
                    self._model.kept,
                    draws,
                    out,
                    min(todo.size, 4 * self._threads),
                    self._model.upkeep,
                )
            else:
                kernel.run_serial(
                    todo,
                    first,
                    self._t,
                    self._model.system,
                    self._model.kept,
                    draws,
                    out,
                    self._model.upkeep,
                )
            codes = status[todo - first]
            if np.any(codes < 0):
                short = set()
                if np.any(codes == -1):
                    short.add("room")
                if np.any(codes == -2):
                    short.add("records")
                if np.any(codes == -3):
                    short.add("used")
                return short
            short = todo[codes > 0]
            columns = self._store.columns
            for s, index in {
                (int(code) - 1, int(r) // int(columns[code - 1]))
                for r, code in zip(short, codes[codes > 0])
            }:
                self._store.extend(s, index)
            todo = short
        return set()

    def _draws(self, first: int, stop: int) -> tuple:
        """The store's arrays for simulations ``first`` to ``stop``, the
        draws in a buffer kept from batch to batch."""
        parts, offsets, rows, first_block, columns = self._store.arrays(
            first, stop
        )
        total = sum(part.size for part in parts)
        if self._flat.size < total:
            self._flat = np.empty(max(total, int(1.25 * self._flat.size)))
        flat = self._flat[: max(total, 1)]
        if parts:
            np.concatenate(parts, out=flat[:total])
        return flat, offsets, rows, first_block, columns

    def _add(self, out, size: int) -> None:
        """Add a batch's simulations to the tally, in order: as
        ``_Tally.add`` would, one at a time (its totals exactly)."""
        (
            uptime,
            node,
            counts,
            system,
            change_count,
            change_times,
            change_deltas,
            cost,
            by_category,
            by_node,
            _,
            cap_start,
            cap_count,
            cap_times,
            cap_masks,
            rec_start,
            rec_count,
            rec_times,
            rec_which,
            rec_planned,
            change_cause,
            change_index,
            change_planned,
            unplanned,
            used_count,
            used_times,
            used_shelf,
        ) = out
        tally = self._tally
        tally.n += size
        if self._shelves is not None:
            # Each simulation's demands on the shelves, in order: their
            # records are the shelves' own, worked out if they are asked for.
            made = np.arange(self._used) < used_count[:, None]
            tally.shelves.append_block(
                self._shelves,
                self._t,
                used_count,
                used_times[made],
                used_shelf[made],
            )
        if self._recording:
            from repyability.rbd._timeline_runs import Block

            changed_at, counted = self._kernel.changes_and_counted(
                rec_count, rec_times, rec_which, rec_planned, self._model.n
            )
            bounds, offsets, times, planned = changed_at
            changed = np.zeros(size + 1, np.int64)
            np.cumsum(change_count, out=changed[1:])
            made = np.arange(change_times.shape[1]) < change_count[:, None]
            tally.histories.add_block(
                Block(
                    rec_start.copy(),
                    bounds,
                    offsets,
                    times,
                    planned,
                    np.full(size, self._model.system[14], np.int8),
                    changed,
                    change_times[made],
                    change_cause[made].astype(np.int64),
                    change_index[made],
                    change_planned[made].astype(bool),
                    counted=counted,
                )
            )
            # Each simulation's cost beside its histories (for a
            # conditional run's modules).
            if self._model.has_costs:
                tally.cost_samples.extend(cost.tolist())
                costed = len(self._model.costed)
                tally.fold_costs(np.hstack([by_category, by_node[:, :costed]]))
            return
        tally.uptimes.extend(uptime.tolist())
        failures, restorations, planned = system.sum(axis=0).tolist()
        tally.system_failures += failures
        tally.system_restorations += restorations
        tally.system_planned_outages += planned
        tally.fold_columns(uptime, node[:, :, 0], node[:, :, 1], node[:, :, 2])
        if self._model.split:
            # The time each was down unplanned (see _unplanned).
            tally.add_unplanned(unplanned)
        for i, added in enumerate(counts.sum(axis=0).tolist()):
            tally.counts[i] = [a + b for a, b in zip(tally.counts[i], added)]
        kept = np.arange(change_times.shape[1]) < change_count[:, None]
        tally.add_changes(
            change_times[kept], change_deltas[kept].astype(np.int64)
        )
        if self._model.has_costs:
            tally.cost_samples.extend(cost.tolist())
            costed = len(self._model.costed)
            tally.fold_costs(np.hstack([by_category, by_node[:, :costed]]))
        if self._capacity is not None:
            self._capacity_into(
                tally, cap_start, cap_count, cap_times, cap_masks
            )

    def _states_of(self, masks: np.ndarray) -> np.ndarray:
        """The indices of the capacity states with the components up that
        ``masks``' bits say (``_CapacityRecorder``'s, each worked out once,
        those not met yet together)."""
        known = self._states
        new = [mask for mask in masks.tolist() if mask not in known]
        if new:
            columns, levels = self._columns, self._levels
            for mask, state in zip(new, self._evaluated(new)):
                known[mask] = len(columns[0])
                columns[0].append(state.finite_mean)
                columns[1].append(state.unlimited)
                columns[2].append(state.delivered)
                columns[3].append(len(columns[5]))
                columns[4].append(len(state.levels))
                columns[5].extend(
                    levels.setdefault(level, len(levels))
                    for level in state.levels
                )
                columns[6].extend(state.probabilities)
            self._table = None
        return np.array([known[mask] for mask in masks.tolist()], np.int64)

    def _evaluated(self, masks: list) -> list:
        """The capacity states that ``masks``' bits say."""
        from ._tally import _InState

        held = np.array(masks, dtype=np.int64)[:, None]
        up = (held >> np.arange(len(self._nodes))) & 1
        if not self._capacity.markov:
            return self._capacity.evaluate(self._nodes, up)
        # Some of the bits say which state a Markov component is in.
        chains: Any = self._model.upkeep[self._kernel._CHAINS]
        followed = {
            node: (int(row[6]), bits)
            for node, row in zip(self._nodes, chains[0])
            for bits in [_state_bits(self._rbd).get(node)]
            if bits is not None and row[6] >= 0
        }
        return self._capacity.states(
            [
                frozenset(
                    node
                    for node, works in zip(self._nodes, row)
                    if not works and node not in followed
                )
                | {
                    _InState(node, mask >> shift & (1 << bits) - 1)
                    for node, (shift, bits) in followed.items()
                }
                for mask, row in zip(masks, up)
            ]
        )

    def _capacity_into(self, tally, starts, counts, times, masks) -> None:
        """Follow the capacity of a batch's simulations from what the loop
        recorded (see ``_kernel.trace_capacity``), and add it to the tally
        as ``_Tally.add`` adds each simulation's: its exact totals the
        same in any order."""
        from repyability.rbd._exact import ExactSum
        from repyability.rbd._time_order import _add_at

        kept = np.arange(times.shape[1]) < counts[:, None]
        visited = np.unique(np.concatenate([starts, masks[kept]]))
        indices = self._states_of(visited)
        if self._table is None:
            columns = self._columns
            self._table = (
                np.array(columns[0], float),
                np.array(columns[1], np.int64),
                np.array(columns[2], float),
                np.array(columns[3], np.int64),
                np.array(columns[4], np.int64),
                np.array(columns[5], np.int64),
                np.array(columns[6], float),
            )
        (
            change_times,
            change_steps,
            free_times,
            free_steps,
            spent,
            offsets,
            share,
        ) = self._kernel.trace_capacity(
            starts,
            counts,
            times,
            masks,
            visited,
            indices,
            self._t,
            self._table,
        )
        tally.add_capacity(
            (change_times, change_steps, free_times, free_steps)
        )
        levels = list(self._levels)
        for k in np.flatnonzero(np.diff(offsets)).tolist():
            a, b = offsets[k], offsets[k + 1]
            _add_at(
                tally.capacity_time,
                levels[k],
                float(spent[a]) if b - a == 1 else ExactSum(spent[a:b]),
            )
        if self._capacity.demand is not None:
            tally.delivered.extend(share.tolist())

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
