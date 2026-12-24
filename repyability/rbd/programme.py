"""Mission programmes (UC-152 to UC-155 of the maintenance README): a fleet
that flies one mission again and again, looked after on the ground.

A ``PhasedMission`` is one mission and a ``Campaign`` its legs flown
whatever has failed. A *programme* lays an operation over the mission: the
missions fall due at given times, each is flown by a member of the fleet
that is ready, and a member back from one is turned round, repaired and
serviced, with the crews and the spares there are, before it can fly
again.

What it is given is checked here, and its rules are stated once, in
``_programme_play``, which plays programmes out. The parts used when every
mission is flown need no playing (``_programme_exact``), and the spares to
hold for a target are searched for in ``_programme_stock``.
"""

import dataclasses
import math
from typing import (
    Any,
    Collection,
    Dict,
    Hashable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd import (
    _fleet_inputs,
    _programme_exact,
    _programme_play,
    _programme_results,
    _programme_stock,
    routes,
)
from repyability.rbd._campaign_runs import _age_at
from repyability.rbd._from_zero import from_zero
from repyability.rbd._mission_settings import (
    Life,
    PhasedLife,
    _carried,
    _probability,
    behaviour,
)
from repyability.rbd._model_utils import MODEL_ERRORS, is_fixed_probability
from repyability.rbd._montecarlo import check_count
from repyability.rbd._programme_play import (
    SAME,
    Plan,
    Visit,
    instant,
)
from repyability.rbd._sampling import replayed_sampler
from repyability.rbd._streams import entropy_of
from repyability.rbd._units import diagram_unit, stamp_unit
from repyability.rbd._window_report import window_ends
from repyability.rbd.dependencies import check_repaired
from repyability.rbd.helper_classes import PerfectUnreliability
from repyability.rbd.node_state import NodeState
from repyability.rbd.non_repairable_rbd import NonRepairableRBD
from repyability.rbd.repeated_node import RepeatedNode
from repyability.rbd.results import (
    ProgrammeResult,
    ProgrammeSpares,
    ProgrammeStock,
)
from repyability.utils import checks
from repyability.utils.deprecation import refuse_removed_names

#: What a task's interval is counted in.
OPERATING, MISSIONS, CALENDAR = "operating", "missions", "calendar"

#: The programmes simulated unless asked for more or fewer.
SAMPLES = 1000


def _names(value: Any, what: str) -> Tuple[Hashable, ...]:
    """``value``, a collection of components' names, as a tuple."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Collection):
        raise TypeError(
            f"{what} must be a list of components' names, got {value!r}."
        )
    return tuple(dict.fromkeys(value))


def _job_time(value: Any, what: str) -> Any:
    """How long a job takes, checked: a number, or a model of the time
    that can be drawn from."""
    if checks.is_number(value):
        if not 0.0 <= float(value) < math.inf:
            raise ValueError(
                f"{what} must be a finite time, 0 or more, or a model of "
                f"the time, got {value!r}."
            )
        return float(value)
    checks.no_distribution(value, what)
    if (
        value is None
        or is_fixed_probability(value)
        or not callable(getattr(value, "sf", None))
        or replayed_sampler(value) is None
    ):
        raise TypeError(
            f"{what} must be a time (a number) or a model of the time (a "
            "surpyval distribution, such as surv.LogNormal.from_params("
            f"[1.0, 0.5])), got {value!r}."
        )
    return from_zero(value)


@dataclasses.dataclass(frozen=True)
class ProgrammeTask:
    """Work a [`MissionProgramme`][repyability.MissionProgramme] does on
    each member every so often: a service, a planned replacement, or a
    check for failures that do not show.

    A task is done on the ground, and the member cannot fly until it is
    over. One counted in missions or in hours flown is done as a member
    lands, before the mission that would take it past the interval. One on
    the calendar is due at set times, and done then, or as the member lands
    if it is away. See the [programmes guide](../guide/programmes.md).

    Parameters
    ----------
    name : Hashable
        The task's name, distinct in its programme.
    interval : float
        How often it is due, more than 0.
    basis : str
        What ``interval`` is counted in: ``"operating"``, the member's
        time flown; ``"missions"``, the missions it has flown (``1``: after
        each); or ``"calendar"``, the programme's time, whatever is flown.
    duration : float or model, optional
        How long it takes: a time, or a model of it. By default 0, no
        time. For a task that replaces components, each one takes this
        long, as a job of its own.
    replaces : sequence of Hashable, optional
        The components it replaces, each by a new one, failed or not. By
        what has been flown, each is replaced once *it* has flown the
        interval since it was fitted.
    checks : sequence of Hashable, optional
        The components it checks: a failure that did not show is found,
        and repaired once the check is over. They are ones the programme
        names in ``hidden``, or that a phase of the mission has on
        standby.
    since : float or dict, optional
        How far into the interval each member is as the programme starts,
        in what the interval is counted in: a number, or one by member. By
        default 0. For a task that replaces components by what has been
        flown it is not given: each component's age says it.

    Raises
    ------
    TypeError
        If a name, a duration or a list of components is not one.
    ValueError
        If a number is out of its range, ``basis`` is not one of the
        three, or a task both replaces and checks.

    Examples
    --------
    >>> from repyability import ProgrammeTask
    >>> service = ProgrammeTask("service", 100.0, "operating", duration=8.0)
    >>> overhaul = ProgrammeTask(
    ...     "engine change", 1000.0, "operating", replaces=["engine"]
    ... )
    >>> check = ProgrammeTask("walk-round", 1, "missions", checks=["pump"])
    >>> check.checks
    ('pump',)
    """

    name: Hashable
    interval: float
    basis: str
    duration: Any = dataclasses.field(default=0.0, kw_only=True)
    replaces: Tuple[Hashable, ...] = dataclasses.field(
        default=(), kw_only=True
    )
    checks: Tuple[Hashable, ...] = dataclasses.field(default=(), kw_only=True)
    since: Any = dataclasses.field(default=0.0, kw_only=True)

    def __post_init__(self):
        _fleet_inputs.hashable(self.name, "A task's name")
        what = f"Task {self.name!r}"

        def keep(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        keep("interval", checks.positive(self.interval, f"{what}: interval"))
        try:
            checks.one_of("basis", self.basis, (OPERATING, MISSIONS, CALENDAR))
        except ValueError as error:
            raise ValueError(f"{what}: {error}") from None
        if self.basis == MISSIONS:
            keep(
                "interval",
                checks.whole_number(self.interval, f"{what}: interval"),
            )
        keep("duration", _job_time(self.duration, f"{what}: duration"))
        keep("replaces", _names(self.replaces, f"{what}: replaces"))
        keep("checks", _names(self.checks, f"{what}: checks"))
        if self.replaces and self.checks:
            raise ValueError(
                f"{what} both replaces components and checks some: give two "
                "tasks, one for each."
            )
        since = (
            dict(self.since)
            if isinstance(self.since, Mapping)
            else {None: self.since}
        )
        for member, value in since.items():
            number = checks.number_or_nan(value)
            if not 0.0 <= number < math.inf:
                whose = "" if member is None else f" of member {member!r}"
                raise ValueError(
                    f"{what}: since{whose} must be a finite number, not "
                    f"negative, got {value!r}."
                )
            since[member] = number
        if self.replaces and self.basis != CALENDAR and any(since.values()):
            raise ValueError(
                f"{what} replaces each component by what that has flown "
                "since it was fitted, which its age says: give the ages "
                "(fleet={member: {component: age}}) and no since."
            )
        keep(
            "since", since if isinstance(self.since, Mapping) else since[None]
        )

    def since_of(self, member: Hashable) -> float:
        """How far into the interval ``member`` is as the programme
        starts.

        Parameters
        ----------
        member : Hashable
            The member's name.
        """
        if isinstance(self.since, Mapping):
            return float(self.since.get(member, 0.0))
        return float(self.since)


def _has_chances(model: Any) -> bool:
    """Whether a component's ``model`` is made of others, and one of them is
    a probability of failing."""
    parts: Any = ()
    if isinstance(model, NonRepairableRBD):
        parts = model.reliabilities.values()
    elif isinstance(model, RepeatedNode):
        parts = [model.model]
    return any(is_fixed_probability(p) or _has_chances(p) for p in parts)


class Played:
    """The mission as a programme's members fly it, over and over: a block
    whose life model changes by phase takes the phases' models one by one,
    so that its age is carried from one mission into the next."""

    #: Nothing is repaired in flight.
    repairability: Dict[Hashable, Any] = {}

    def __init__(self, mission):
        self.phases = mission.phases
        self.duration = float(mission.duration)
        self.components = mission.components
        self._settings = mission._settings
        self._lives = {}
        for node, life in mission._lives.items():
            if isinstance(life.model, PhasedLife):
                # It starts with the first phase to use the block; in those
                # before, a unit is on the model that it first runs on.
                models = life.models()
                models = models[:1] * (len(self.phases) - len(models)) + models
                life = Life(models[0], models, life.clock)
            self._lives[node] = life

    def standby(self) -> List[Hashable]:
        """The blocks on standby in some phase."""
        idle = {
            node
            for phase in self._settings
            for node in phase.standby_order(self.components)
        }
        return [node for node in self.components if node in idle]

    def reading(self, node: Hashable) -> float:
        """What the running clock of block ``node`` reads as the mission
        ends, had it run from its start."""
        last = self.phases[-1]
        span = self._lives[node].clock.span(
            len(self.phases) - 1, last.end - last.duration, last.end
        )
        return float(span[1])

    def added(self, node: Hashable) -> float:
        """The age that running through a mission adds to block ``node``,
        on its first phase's model."""
        life = self._lives[node]
        if life.per_phase is None:
            return self.reading(node)
        age, start = 0.0, 0.0
        for j, phase in enumerate(self.phases):
            first, last = life.clock.span(j, start, phase.end)
            age = _carried(
                life.at(j),
                life.at((j + 1) % len(self.phases)),
                age + last - first,
            )
            start = phase.end
        return float(age)


@refuse_removed_names
class MissionProgramme:
    """A fleet that flies one mission again and again: aircraft on a sortie
    programme, trucks on a delivery round, ships on a patrol.

    The missions fall due at given times. Each is flown by the next member,
    in the fleet's order, that is ready; with none ready it is not flown,
    and is lost. A mission that fails (an *abort*) takes its planned time
    all the same and is not flown again. A member back from a mission is
    turned round; what failed is replaced from the shelf, a spare used
    being reordered at once; the tasks due are done; and it is ready again
    when all of that is over. A failure of a component in ``hidden``, or of
    one idle on standby, does not show: a task that checks the component
    finds it, or a mission that fails, after which the member is looked
    over. Nothing ages on the ground.

    ``spares_demand`` works out the parts used when every mission is flown
    without simulation; ``simulate`` plays the programme with its crews
    and shelf, for the missions flown and completed and the time members
    are fit to fly; ``spares_stock`` finds the spares to hold for a target.
    Times are the programme's own, from 0, in the unit of the components'
    lives: dates belong to ``repyability.schedule``. For legs flown one
    after another whatever has failed, take a
    [`Campaign`][repyability.Campaign]. See the
    [programmes guide](../guide/programmes.md) for which to use when, and
    for every rule.

    Parameters
    ----------
    mission : PhasedMission
        The mission each member flies. Its blocks may be on standby,
        guaranteed, used by their demands or on lives that change by phase;
        it has no repairs during its phases and no common-cause groups. A
        component that is a probability of failing
        (``surpyval.FixedEventProbability``) has that chance in every
        mission, whatever it has flown.
    fleet : int or dict
        How many members there are, all new (named 1, 2, ...); or each
        member's components' states as the programme starts, by member then
        component: an age, or a ``NodeState(age=, alive=)``. A component
        left out is new; one that has failed is replaced first.
    demand : int or sequence of float
        How many missions fall due in each ``per``, evenly spread from its
        start; or when they do, times from 0 (one given twice is two
        missions at once): within each ``per`` where that is given, and
        otherwise the programme's only ones.
    per : float, optional
        The length of the period ``demand`` is for (a day), which repeats.
    turnaround : float, optional
        How long a member back from a mission takes to be ready for the
        next with nothing to repair, by default 0.
    repair_time : float, model or dict, optional
        How long replacing a failed component takes, once a spare is in
        hand: a time or a model of it, for every component or by component
        (one left out takes none). By default 0.
    tasks : sequence of ProgrammeTask, optional
        What is done to each member every so often.
    hidden : sequence of Hashable, optional
        The components whose failures do not show as a member lands.
    repair_crews : int, optional
        How many jobs (repairs and tasks) can be under way at once, over
        the whole fleet, each taking one crew from its start to its end; a
        job that takes no time needs none. By default no limit.
    lead_time : float or dict, optional
        How long a spare ordered takes to come: for every part, or by part
        (``inf`` for one that is never resupplied). By default, and for a
        part left out, a spare is always at hand.
    stock : dict, optional
        How many of each part that has a lead time are held, by part: on
        the shelf as the programme starts. A part left out has none. The
        first to land is the first served, its components in the order of
        ``components``.
    parts : dict, optional
        The part each component is, by component, for those that share one.
        A component left out is a part of its own, named as it is.

    Attributes
    ----------
    mission : PhasedMission
        As given.
    fleet : dict
        Each member's components' states at the start, every component
        named.
    components : dict
        Each component's model, by name.
    demand : tuple of float
        When the missions fall due (within each ``per``), in order.
    per, turnaround, tasks, repair_crews
        As given.
    hidden : tuple
        The components whose failures do not show.
    repair_time : dict
        Each component's repair time.
    lead_time : dict
        The lead time of each part that has one.
    stock : dict
        The spares held of each part that has a lead time.
    parts : dict
        Each component's part.
    unit : str or None
        The unit the components' models are in, None if they name none.

    Raises
    ------
    TypeError
        If ``mission`` is not a ``PhasedMission``, or an argument is not
        of a kind it takes.
    ValueError
        If the mission has repairs, common-cause groups or no duration, a
        component never works or has a probability of failing among its
        parts, a number is out of its range, a name is not one of the
        mission's components (or parts, or members), or a check or a stock
        would do nothing.

    Examples
    --------
    One aircraft whose generator fails about every 100 hours, a 2-hour
    sortie due every 4 hours, and 5 hours to change a generator: each
    failure costs the next sortie, so 1 in ``1 + q`` is flown, ``q = 1 -
    exp(-0.02)`` being the chance of a failure in a sortie.

    >>> import surpyval as surv
    >>> from repyability import (
    ...     MissionProgramme, NonRepairableRBD, PhasedMission
    ... )
    >>> generator = surv.Exponential.from_params([0.01])
    >>> aircraft = NonRepairableRBD(
    ...     [("s", "generator"), ("generator", "t")], {"generator": generator}
    ... )
    >>> sortie = PhasedMission([("flight", 2.0, aircraft)])
    >>> programme = MissionProgramme(
    ...     sortie, fleet=1, demand=6, per=24.0, repair_time=5.0
    ... )
    >>> result = programme.simulate(240.0, seed=1)
    >>> result.demanded
    60
    >>> round(result.flown_share, 3), round(1 / 1.0198, 3)
    (0.981, 0.981)
    """

    def __init__(
        self,
        mission: Any,
        fleet: Any,
        demand: Any,
        *,
        per: Optional[float] = None,
        turnaround: float = 0.0,
        repair_time: Any = 0.0,
        tasks: Sequence[ProgrammeTask] = (),
        hidden: Collection[Hashable] = (),
        repair_crews: Optional[int] = None,
        lead_time: Any = None,
        stock: Optional[Mapping[Hashable, int]] = None,
        parts: Optional[Mapping[Hashable, Hashable]] = None,
    ):
        self.mission = self._mission(mission)
        self.components: Dict[Hashable, Any] = dict(mission.components)
        self._played = Played(mission)
        self._standby = self._played.standby()
        self.fleet = self._members(fleet)
        self.per = None if per is None else checks.positive(per, "per")
        self.demand = self._demanded(demand)
        self.turnaround = _finite(turnaround, "turnaround")
        self.repair_time = self._repairs(repair_time)
        self.hidden = _names(hidden, "hidden")
        for node in self.hidden:
            self._known(node, "hidden")
        self.tasks = self._scheduled(tasks)
        self.repair_crews = (
            None
            if repair_crews is None
            else checks.whole_number(repair_crews, "repair_crews")
        )
        self.parts = _fleet_inputs.part_names(
            parts, self.components, "the mission"
        )
        self.lead_time = self._lead_times(lead_time)
        self.stock = self._held(stock)
        times: Dict[Hashable, Any] = {
            f"repair_time of {node!r}": time
            for node, time in self.repair_time.items()
        }
        times.update({f"task {t.name!r}": t.duration for t in self.tasks})
        self.unit: Optional[str] = diagram_unit(
            {**self._timed(), **times}, "programme"
        )
        # The age a mission adds to each component; the chance of failing
        # in a mission of one that is a probability; each task's interval in
        # missions (None on the calendar).
        self._added = {n: self._played.added(n) for n in self.components}
        self._chances: Dict[Hashable, float] = {}
        for node, life in self._played._lives.items():
            chance = _probability(life.model)
            if chance is not None:
                at_risk = [
                    behaviour(setting.setting(node)).spends
                    for j, setting in enumerate(self._played._settings)
                    if life.clock.used(j)
                ]
                # None where the first phase that runs it guarantees it.
                self._chances[node] = chance if any(at_risk[:1]) else 0.0
        self._limits = [self._limit(task) for task in self.tasks]

    # -- what is given, checked ---------------------------------------------

    @staticmethod
    def _mission(mission: Any) -> Any:
        from repyability.rbd.phased_mission import PhasedMission

        if not isinstance(mission, PhasedMission):
            raise TypeError(
                "mission must be a PhasedMission, the mission each member "
                f"flies, got {type(mission).__name__}."
            )
        if mission.repairability:
            raise ValueError(
                "The mission repairs blocks during its phases "
                "(repairability), which a programme does not take yet: it "
                "repairs its members on the ground. Give the mission "
                "without them."
            )
        if mission.ccf_groups:
            raise ValueError(
                "The mission has common-cause groups, which a programme does "
                "not take yet: give it without them."
            )
        check_repaired(
            mission._dependencies, mission.components, "a programme"
        )
        if not mission.duration > 0.0:
            raise ValueError(
                "The mission has no duration, so a member that flies it is "
                "back at once: give its phases their durations."
            )
        for node, model in mission.components.items():
            if model is PerfectUnreliability:
                raise ValueError(
                    f"Component {node!r} never works (PerfectUnreliability), "
                    "so a programme would replace it after every mission: "
                    "take it out of the diagram, or give it a model of its "
                    "life."
                )
        for node, life in mission._lives.items():
            if any(map(_has_chances, life.models())):
                raise ValueError(
                    f"The model of component {node!r} is made of parts, and "
                    "one or more of them is a probability of failing "
                    "(surpyval.FixedEventProbability), which a programme "
                    "takes anew in each mission: draw those parts as "
                    "components of the mission's diagrams."
                )
        return mission

    def _members(self, fleet) -> Dict[Hashable, Dict[Hashable, NodeState]]:
        if not isinstance(fleet, Mapping):
            try:
                count = checks.whole_number(fleet, "fleet")
            except ValueError as error:
                raise ValueError(
                    f"{str(error)[:-1]}: how many members there are, or a "
                    "dict of their components' states, {member: "
                    "{component: age}}."
                ) from None
            fleet = {number: {} for number in range(1, count + 1)}
        if not fleet:
            raise ValueError("A programme needs at least one member.")
        return _fleet_inputs.member_states(
            fleet, self.components, "the mission", "a programme"
        )

    def _demanded(self, demand) -> Tuple[float, ...]:
        """When missions fall due, within each ``per`` if one is given."""
        if checks.is_number(demand):
            count = checks.whole_number(demand, "demand")
            if self.per is None:
                raise ValueError(
                    f"demand is {count} missions in each period: give the "
                    "period's length, per= (24.0 for a day of 24 hours), or "
                    "the times they are due as a list."
                )
            return tuple(self.per * k / count for k in range(count))
        times = np.sort(np.ravel(checks.real_array(demand, "demand")))
        most = math.inf if self.per is None else self.per
        if (
            not times.size
            or not np.all(np.isfinite(times))
            or times[0] < 0.0
            or times[-1] >= most
        ):
            within = "" if self.per is None else f" and before per, {most:g}"
            raise ValueError(
                "demand must be how many missions fall due in each per, or "
                f"their times, a list of finite numbers from 0{within}; got "
                f"{demand!r}."
            )
        return tuple(float(t) for t in times)

    def _known(self, node: Hashable, what: str) -> None:
        """Raise unless ``node``, given in ``what``, is a component."""
        if node not in self.components:
            raise ValueError(
                f"{what} names {node!r}, which is not a component of the "
                f"mission: they are {list(self.components)!r}."
            )

    def _repairs(self, repair_time) -> Dict[Hashable, Any]:
        if not isinstance(repair_time, Mapping):
            time = _job_time(repair_time, "repair_time")
            return dict.fromkeys(self.components, time)
        for node in repair_time:
            self._known(node, "repair_time")
        return {
            node: _job_time(
                repair_time.get(node, 0.0), f"repair_time of {node!r}"
            )
            for node in self.components
        }

    def _scheduled(self, tasks) -> Tuple[ProgrammeTask, ...]:
        if isinstance(tasks, ProgrammeTask):
            tasks = (tasks,)
        seen: set = set()
        for task in tasks:
            if not isinstance(task, ProgrammeTask):
                raise TypeError(
                    "tasks must be a list of ProgrammeTask, got "
                    f"{task!r} in it."
                )
            what = f"Task {task.name!r}"
            if task.name in seen:
                raise ValueError(f"Two tasks are named {task.name!r}.")
            seen.add(task.name)
            for node in task.replaces:
                self._known(node, f"{what}: replaces")
            for node in task.checks:
                self._known(node, f"{what}: checks")
                if node not in self.hidden and node not in self._standby:
                    raise ValueError(
                        f"{what} checks {node!r}, whose failures show by "
                        "themselves as a member lands, so the check would "
                        "find nothing: name it in hidden if they do not."
                    )
            if isinstance(task.since, Mapping):
                for member in task.since:
                    if member not in self.fleet:
                        raise ValueError(
                            f"{what}: since names {member!r}, which is not "
                            "a member of the fleet: they are "
                            f"{list(self.fleet)!r}."
                        )
            flown = self._played.duration
            if task.basis == OPERATING and (
                task.interval * (1.0 + SAME) < flown
            ):
                raise ValueError(
                    f"{what} is due every {task.interval:g} of operating "
                    f"time, less than a mission's {flown:g}, and a task is "
                    'done between missions: give basis="missions", '
                    "interval=1 for one after every mission."
                )
        return tuple(tasks)

    def _lead_times(self, lead_time) -> Dict[Hashable, float]:
        parts = list(dict.fromkeys(self.parts.values()))
        if lead_time is None:
            return {}
        if not isinstance(lead_time, Mapping):
            lead_time = dict.fromkeys(parts, lead_time)
        for part, time in lead_time.items():
            if part not in parts:
                raise ValueError(
                    f"lead_time names {part!r}, which is no component's "
                    f"part: the parts are {parts!r}."
                )
            if not checks.number_or_nan(time) >= 0.0:
                raise ValueError(
                    f"The lead_time of part {part!r} must be a time, 0 or "
                    "more (inf for a part that is never resupplied), got "
                    f"{time!r}."
                )
        return {p: float(lead_time[p]) for p in parts if p in lead_time}

    def _held(self, stock) -> Dict[Hashable, int]:
        held = _fleet_inputs.stock_held(stock, self.parts.values())
        for part, count in held.items():
            if count and part not in self.lead_time:
                raise ValueError(
                    f"stock holds {count} of part {part!r}, which has no "
                    "lead time, so a spare is always at hand: give its "
                    "lead_time (inf if it is never resupplied), or leave "
                    "it out of stock."
                )
        return {part: held[part] for part in self.lead_time}

    def _timed(self) -> Dict[Hashable, Any]:
        """The components whose lives are in the mission's unit of time
        (not in demands in every phase)."""
        return {
            node: model
            for node, model in self.components.items()
            if any(
                node not in phase.demands for phase in self.mission._settings
            )
        }

    def _limit(self, task: ProgrammeTask) -> Optional[float]:
        """``task``'s interval in missions, a hair more, so that a count
        that only rounding takes past it is within it."""
        if task.basis == CALENDAR:
            return None
        interval = task.interval * (1.0 + SAME)
        return (
            interval
            if task.basis == MISSIONS
            else interval / self._played.duration
        )

    # -- what the analyses read ---------------------------------------------

    def _gone_by(self, task: ProgrammeTask, member: Hashable) -> float:
        """How many missions into the interval of ``task`` a ``member`` is
        at the start."""
        since = task.since_of(member)
        if task.basis == OPERATING:
            return since / self._played.duration
        return since

    def _flown_by(self, node: Hashable, age: float) -> float:
        """How many missions a unit of component ``node`` that is ``age``
        old has flown: those that running through each takes to age it so
        (0 for one that no mission ages)."""
        added = self._added[node]
        return age / added if added > 0.0 else 0.0

    def _plan(self, stops: np.ndarray) -> Plan:
        """The missions and the calendar's tasks due before the last of
        ``stops``, the ends of the periods."""
        ends = np.array([instant(t) for t in stops])
        end = ends[-1]
        if self.per is None:
            due = [instant(t) for t in self.demand]
        else:
            due = [
                instant(cycle * self.per + t)
                for cycle in range(math.ceil(end / self.per) + 1)
                for t in self.demand
            ]
        times = np.array([t for t in due if t < end], dtype=float)
        visits: Dict[Tuple[float, int], List[int]] = {}
        for k, task in enumerate(self.tasks):
            if task.basis != CALENDAR:
                continue
            for number, member in enumerate(self.fleet):
                first = max(task.interval - task.since_of(member), 0.0)
                count = max(math.ceil((end - first) / task.interval) + 1, 0)
                for j in range(count):
                    t = instant(first + j * task.interval)
                    if t < end:
                        visits.setdefault((t, number), []).append(k)

        def period(t: Any) -> Any:
            return np.searchsorted(ends, t, side="right")

        return Plan(
            starts=np.concatenate([[0.0], ends[:-1]]),
            ends=ends,
            due=times,
            period=period(times),
            visits=[
                Visit(t, int(period(t)), number, tuple(found))
                for (t, number), found in sorted(visits.items())
            ],
        )

    def _require_draws(self) -> None:
        """Refuse to simulate lives that cannot be drawn one by one from
        uniform numbers."""
        for node, life in self._played._lives.items():
            aged = any(
                units[node].alive and units[node].age > 0.0
                for units in self.fleet.values()
            )
            model = life.at(0)
            if replayed_sampler(model) is None:
                raise NotImplementedError(
                    f"The life of component {node!r} cannot be drawn from "
                    "uniform numbers: give it a surpyval distribution, or a "
                    "node of the package made of them."
                )
            if not aged or node in self._chances:
                continue
            try:
                # Infinite for one that more likely than not never fails.
                ages = _age_at(model, np.array([0.5, 1e-3]))
                drawn = not np.isnan(ages).any()
            except MODEL_ERRORS:
                drawn = False
            if not drawn:
                raise NotImplementedError(
                    f"The life of component {node!r} has no inverse survival "
                    "or quantile function, by which the life left to a unit "
                    "that is not new is drawn: start each of its units new "
                    "(fleet), or give it a surpyval distribution or a diagram "
                    "of its parts."
                )

    # -- the analyses -------------------------------------------------------

    def _periods(
        self, ends, width, count, levels
    ) -> Tuple[Plan, Tuple[float, ...], bool]:
        """The programme over the periods asked for, the percentiles
        checked, and whether one horizon was, whose values are numbers."""
        from repyability.maintenance._window_cost import _level

        given = np.ravel(checks.real_array(levels, "levels")).tolist()
        return (
            self._plan(window_ends(ends, width, count)),
            tuple(_level(q) for q in given),
            ends is not None and np.ndim(ends) == 0,
        )

    def spares_demand(
        self,
        ends: Any = None,
        *,
        width: Optional[float] = None,
        count: Optional[int] = None,
        levels: Sequence[float] = (5.0, 95.0),
    ) -> ProgrammeSpares:
        """The parts the programme uses when every mission is flown, by
        part and period: how many are expected, and how much that can vary.

        Worked out without simulation, each part's failures counted on its
        own running time through the missions its member flies. The members
        take turns, and are taken to be ready for each mission: the spares
        and crews suffice, and what is done on the ground (which is not
        timed here) is over by a member's next mission. ``simulate`` plays
        the programme with them as they are.

        Parameters
        ----------
        ends : float or sequence of float, optional
            How far ahead: one horizon, whose values are then numbers, or
            the ends of periods one after another from 0, increasing.
        width : float, optional
            Instead of ``ends``, the length of each of ``count`` periods.
        count : int, optional
            How many periods of length ``width``.
        levels : sequence of float, optional
            The percentiles to give of each number used, from 0 to 100, by
            default the 5th and the 95th, between which it falls 9 times
            in 10.

        Returns
        -------
        ProgrammeSpares
            By part, and by period where there are several: the number
            expected (after a failure, by a task, and in all), its
            percentiles and its distribution.

        Raises
        ------
        NotImplementedError
            If the mission has blocks on standby, a hidden failure can wait
            for a check, or a check between two missions may find a new unit
            dead on arrival: ``simulate`` counts their parts.
        ValueError
            If a member is due to fly again before it is back from its
            last mission and turned round, whatever fails; or the periods
            or ``levels`` are not as above.

        Examples
        --------
        Twelve aircraft fly 40 sorties of 1.5 hours a day for 30 days, each
        on a generator that fails once in 900 hours: 1,800 hours use 2, or
        a little less, as a generator that fails in a sortie is replaced
        after it.

        >>> import surpyval as surv
        >>> from repyability import (
        ...     MissionProgramme, NonRepairableRBD, PhasedMission
        ... )
        >>> generator = surv.Exponential.from_params([1 / 900])
        >>> aircraft = NonRepairableRBD(
        ...     [("s", "generator"), ("generator", "t")],
        ...     {"generator": generator},
        ... )
        >>> programme = MissionProgramme(
        ...     PhasedMission([("flight", 1.5, aircraft)]),
        ...     fleet=12,
        ...     demand=40,
        ...     per=24.0,
        ... )
        >>> month = programme.spares_demand(720.0)
        >>> round(month.used["generator"], 4)
        1.9983
        >>> month.percentiles["generator"].tolist()
        [0.0, 5.0]
        >>> month.demand["generator"].stock(0.99)
        6
        """
        plan, levels, alone = self._periods(ends, width, count, levels)
        used = _programme_exact.spares_used(self, plan)
        results = _programme_results
        found = results.spares(self, plan, used, levels, alone)
        if not alone:
            found = dataclasses.replace(
                found,
                total=stamp_unit(
                    results.spares(
                        self,
                        results.together(plan),
                        results.whole(used),
                        levels,
                        True,
                    ),
                    self.unit,
                ),
            )
        return stamp_unit(found, self.unit)

    def simulate(
        self,
        ends: Any = None,
        *,
        width: Optional[float] = None,
        count: Optional[int] = None,
        levels: Sequence[float] = (5.0, 95.0),
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> ProgrammeResult:
        """Play the programme out: the missions flown, completed, aborted
        and lost, the time members are fit to fly, and the parts used.

        Each simulated programme draws every unit's life and every job's
        time, and follows the fleet from mission to mission: who is ready,
        what fails, what is found, and what waits for a crew or a spare.
        See the [programmes guide](../guide/programmes.md) for every rule.

        Parameters
        ----------
        ends : float or sequence of float, optional
            How far ahead: one horizon, whose values are then numbers, or
            the ends of periods one after another from 0, increasing.
        width : float, optional
            Instead of ``ends``, the length of each of ``count`` periods.
        count : int, optional
            How many periods of length ``width``.
        levels : sequence of float, optional
            The percentiles to give of the missions flown and completed and
            the parts used, from 0 to 100, by default the 5th and the 95th.
        mc_samples : int, optional
            How many programmes to simulate, by default 1,000.
        seed : int, optional
            The seed, for a run that can be repeated.

        Returns
        -------
        ProgrammeResult
            The means, by period where there are several, with their
            standard errors.

        Raises
        ------
        NotImplementedError
            If a component's life, or what is left of it to a unit that is
            not new, cannot be drawn from uniform numbers.
        ValueError
            If the periods, ``levels``, ``mc_samples`` or ``seed`` are not
            as above.

        Examples
        --------
        Three aircraft, each with an engine that wears out at about 200
        hours, fly two 4-hour sorties at 8 and two more at 14 every day. An
        engine takes a day to change, and 10 days to come once ordered; one
        is held.

        >>> import surpyval as surv
        >>> from repyability import (
        ...     MissionProgramme, NonRepairableRBD, PhasedMission
        ... )
        >>> engine = surv.Weibull.from_params([225.0, 2.0])
        >>> aircraft = NonRepairableRBD(
        ...     [("s", "engine"), ("engine", "t")], {"engine": engine}
        ... )
        >>> programme = MissionProgramme(
        ...     PhasedMission([("flight", 4.0, aircraft)]),
        ...     fleet=3,
        ...     demand=[8.0, 8.0, 14.0, 14.0],
        ...     per=24.0,
        ...     repair_time=24.0,
        ...     lead_time=240.0,
        ...     stock={"engine": 1},
        ... )
        >>> quarter = programme.simulate(2160.0, seed=1)
        >>> quarter.demanded
        360
        >>> round(quarter.flown_share, 3)
        0.986
        >>> round(quarter.standard_errors["flown_share"], 4)
        0.0006
        >>> round(quarter.fill_rates["engine"], 2)
        0.57
        """
        plan, levels, alone = self._periods(ends, width, count, levels)
        size = SAMPLES if mc_samples is None else mc_samples
        check_count(size, False, "mc_samples", least=2)
        self._require_draws()
        tally = _programme_play.simulate(
            self, plan, self.stock, int(size), entropy_of(seed)
        )
        return self._result(plan, tally, levels, alone)

    def spares_stock(
        self,
        horizon: float,
        *,
        flown: Optional[float] = None,
        completed: Optional[float] = None,
        fit: Optional[float] = None,
        prices: Optional[Mapping[Hashable, float]] = None,
        tries: int = 20,
        mc_samples: Optional[int] = None,
        seed=None,
    ) -> ProgrammeStock:
        """The cheapest spares to hold for enough of the missions to be
        flown, or for the fleet to be fit to fly enough of the time.

        How many of each part with a lead time to have on the shelf as the
        programme starts, each one used being reordered at once (the
        programme's own ``stock`` is left aside). The programme is played
        out with one stock after another, on the same draws, so that they
        differ by the spares alone: first with every part at hand, which
        says whether the target is within reach; then for the fewest of
        each part with the others at hand, below which none can go; then
        adding the spare the fleet waits for most for its price until the
        target is met; and last each cheaper stock that those tried do not
        rule out. Each stock tried is a simulation, so a long programme
        takes a while: try it with few ``mc_samples`` first.

        Parameters
        ----------
        horizon : float
            How far ahead: the programme from 0 up to it.
        flown : float, optional
            The share of the missions due that are to be flown, up to 1.
        completed : float, optional
            Or the share that are to be completed: flown, and not failed.
        fit : float, optional
            Or the share of the fleet's time that a member is to be fit to
            fly. One of the three is given.
        prices : dict, optional
            What a spare of each part with a lead time costs, by part, all
            more than 0. By default each costs the same, and the fewest
            spares are found.
        tries : int, optional
            How many cheaper stocks to try, at most, once one meets the
            target, by default 20: enough for a few parts. With many, the
            result's ``cheapest`` may be False, and more can be given.
        mc_samples : int, optional
            How many programmes to simulate for each stock, by default
            1,000.
        seed : int, optional
            The seed, for a search that can be repeated.

        Returns
        -------
        ProgrammeStock
            The spares of each part, their price, the programme with them
            and with every part at hand, and the stocks tried.

        Raises
        ------
        NotImplementedError
            If a component's life cannot be drawn from uniform numbers.
        ValueError
            If no part has a lead time, not exactly one target is given,
            no stock meets it (the message says what every part at hand
            gives), or an argument is out of its range.

        Examples
        --------
        The three aircraft of ``simulate``'s example: two engines on the
        shelf see 99% of the quarter's sorties flown, and one does not.

        >>> import surpyval as surv
        >>> from repyability import (
        ...     MissionProgramme, NonRepairableRBD, PhasedMission
        ... )
        >>> engine = surv.Weibull.from_params([225.0, 2.0])
        >>> aircraft = NonRepairableRBD(
        ...     [("s", "engine"), ("engine", "t")], {"engine": engine}
        ... )
        >>> programme = MissionProgramme(
        ...     PhasedMission([("flight", 4.0, aircraft)]),
        ...     fleet=3,
        ...     demand=[8.0, 8.0, 14.0, 14.0],
        ...     per=24.0,
        ...     repair_time=24.0,
        ...     lead_time=240.0,
        ... )
        >>> held = programme.spares_stock(2160.0, flown=0.99, seed=1)
        >>> held.stock, held.cheapest
        ({'engine': 2}, True)
        >>> round(held.share, 3), round(held.at_hand.flown_share, 3)
        (0.999, 0.999)
        """
        self._require_lead_time()
        of, target = self._target(flown=flown, completed=completed, fit=fit)
        priced = self._priced(prices)
        checks.whole_number(tries, "tries", minimum=0)
        plan, levels, _ = self._periods(
            checks.positive(horizon, "horizon"), None, None, (5.0, 95.0)
        )
        if not len(plan.due):
            raise ValueError(
                f"No mission falls due before the horizon, {horizon:g}: give "
                "a longer one."
            )
        size = SAMPLES if mc_samples is None else mc_samples
        check_count(size, False, "mc_samples", least=2)
        self._require_draws()
        found = _programme_stock.Search(
            self, plan, of, target, priced, int(size), entropy_of(seed)
        ).cheapest(int(tries))

        def spend(stock: Mapping[Hashable, int]) -> float:
            return math.fsum(priced[part] * n for part, n in stock.items())

        best = found.best
        result = self._result(plan, best.tally, levels, True)
        return ProgrammeStock(
            stock=best.stock,
            spend=spend(best.stock),
            cheapest=found.cheapest,
            target={of: target},
            share=best.share,
            standard_error=result.standard_errors[f"{of}_share"],
            result=result,
            at_hand=self._result(plan, found.at_hand.tally, levels, True),
            tried=[
                {
                    "stock": played.stock,
                    "spend": spend(played.stock),
                    "share": played.share,
                }
                for played in found.tried
            ],
        )

    def _require_lead_time(self) -> None:
        """Refuse to look for a stock where none is drawn on."""
        if not self.lead_time:
            raise routes.Refused(
                "No part has a lead time, so a spare is always at hand and "
                "there is no stock to find: give lead_time, how long a "
                "spare ordered takes to come (inf for none)."
            )

    @staticmethod
    def _target(**given: Optional[float]) -> Tuple[str, float]:
        """The one target ``given`` for a stock, checked."""
        asked = {name: v for name, v in given.items() if v is not None}
        if len(asked) != 1:
            raise ValueError(
                "Give one target: flown (the share of the missions flown), "
                "completed (the share completed) or fit (the share of the "
                f"fleet's time fit to fly); got {asked or 'none'}."
            )
        ((of, target),) = asked.items()
        if not 0.0 < checks.number_or_nan(target) <= 1.0:
            raise ValueError(
                f"{of} must be a share, more than 0 and no more than 1, got "
                f"{target!r}."
            )
        return of, float(target)

    def _priced(self, prices) -> Dict[Hashable, float]:
        """The price of a spare of each part with a lead time, checked."""
        parts = list(self.lead_time)
        if prices is None:
            return dict.fromkeys(parts, 1.0)
        if not isinstance(prices, Mapping) or set(prices) != set(parts):
            raise ValueError(
                "prices must give what a spare of each part with a lead "
                f"time costs, {{part: price}}: those are {parts!r}; got "
                f"{prices!r}."
            )
        return {
            part: checks.positive(prices[part], f"The price of part {part!r}")
            for part in parts
        }

    def _result(
        self,
        plan: Plan,
        tally: _programme_play.Tally,
        levels: Tuple[float, ...],
        alone: bool,
    ) -> ProgrammeResult:
        """The programmes played out, as the result gives them."""
        results = _programme_results
        found = results.played(self, plan, tally, levels, alone)
        if not alone:
            all_of_it = results.played(
                self,
                results.together(plan),
                {
                    name: counts.sum(axis=1, keepdims=True)
                    for name, counts in tally.items()
                },
                levels,
                True,
            )
            total = stamp_unit(all_of_it, self.unit)
            stamp_unit(total.spares, self.unit)
            found = dataclasses.replace(
                found,
                total=total,
                spares=dataclasses.replace(found.spares, total=total.spares),
            )
        stamp_unit(found.spares, self.unit)
        return stamp_unit(found, self.unit)

    def analysis_routes(self) -> routes.AnalysisRoutes:
        """How each analysis of the programme is computed, found without
        running it: exactly, simulated, or not at all.

        Returns
        -------
        AnalysisRoutes
            For each public analysis, by method name: its ``route``
            (``"exact"``, ``"simulated"`` or ``"refused"``) and the
            ``reason`` (a refusal's is the message the method raises; see
            [`AnalysisRoute`][repyability.AnalysisRoute]).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import (
        ...     MissionProgramme, NonRepairableRBD, PhasedMission
        ... )
        >>> pump = surv.Exponential.from_params([0.01])
        >>> ship = NonRepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
        >>> programme = MissionProgramme(
        ...     PhasedMission([("patrol", 100.0, ship)]),
        ...     fleet=2,
        ...     demand=3,
        ...     per=720.0,
        ... )
        >>> report = programme.analysis_routes()
        >>> report["spares_demand"].route, report["simulate"].route
        ('exact', 'simulated')
        """
        undrawn = routes.refusal(self._require_draws)

        def route(refused, how: str, reason: str, may_refuse: str = ""):
            if refused:
                return routes.AnalysisRoute(routes.REFUSED, refused)
            return routes.AnalysisRoute(how, reason, may_refuse=may_refuse)

        out = routes.AnalysisRoutes()
        out["spares_demand"] = route(
            routes.refusal(lambda: _programme_exact.require(self)),
            routes.EXACT,
            "A place at a time: the chances of when its unit was fitted and "
            "of how many it has used, carried from mission to mission, the "
            "members taking turns; the places independent.",
            "With too few members for each to be back and turned round by "
            "its next mission, not every mission can be flown: simulate().",
        )
        out["simulate"] = route(
            undrawn,
            routes.SIMULATED,
            "Programmes played out mission by mission from the seed's "
            "lives and times: who is ready to fly turns on every member's "
            "failures, crews and spares together.",
        )
        out["spares_stock"] = route(
            routes.refusal(self._require_lead_time) or undrawn,
            routes.SIMULATED,
            "Stock after stock played out on the same seeded programmes, "
            "until the cheapest that meets the target.",
        )
        return out

    def __repr__(self) -> str:
        due = f"{len(self.demand)} missions" + (
            "" if self.per is None else f" every {self.per:g}"
        )
        members = len(self.fleet)
        return (
            f"MissionProgramme({due} of {self._played.duration:g}, "
            f"{members} member{'s' if members > 1 else ''}, "
            f"{len(self.components)} components, "
            f"{len(self.tasks)} tasks)"
        )


def _finite(value: Any, name: str) -> float:
    """``value`` as a float, if it is a finite number, 0 or more."""
    number = checks.number_or_nan(value)
    if not 0.0 <= number < math.inf:
        raise ValueError(
            f"{name} must be a finite number, 0 or more, got {value!r}."
        )
    return number
