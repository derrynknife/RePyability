"""Campaigns (#628, UC-77 of the maintenance README): legs of repeated
missions or operating periods, for one or more members, with the state
carried from one leg into the next.

The hierarchy is phase, mission, leg, campaign. A phase and a mission are
``PhasedMission``'s. A *leg* is one way of operating: a mission flown a
number of times, or a diagram operated for a period at a duty. A
*campaign* is the legs in order, for its *members* (systems of one
design), from each member's state: each component's age and whether it
has failed, and the stock of spare parts.

The rules are stated once, in ``_campaign_play``: nothing feeds back
(every mission is flown whatever has failed), a failed component stays
failed until it is swapped, and a leg that draws on the stock swaps
before its first mission and after each of its missions.
"""

import math
from functools import partial
from typing import (
    Any,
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
    _campaign_exact,
    _campaign_play,
    _campaign_runs,
    _mission_uncertainty,
)
from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd import routes
from repyability.rbd._campaign_play import Fleet, Place
from repyability.rbd._model_utils import is_fixed_probability
from repyability.rbd._units import diagram_unit, stamp_unit
from repyability.rbd.helper_classes import PerfectUnreliability
from repyability.rbd.node_state import NodeState
from repyability.rbd.results import (
    CampaignCompletion,
    CampaignFailures,
    CampaignMissions,
    CampaignState,
    CampaignStates,
)
from repyability.utils import checks
from repyability.utils.checks import (
    is_number,
    number_or_nan,
    one_of,
    simulation_options,
    whole_number,
)
from repyability.utils.deprecation import refuse_removed_names

#: What a refusal of an exact value points to.
_SIMULATE = (
    'Simulate it: method="simulate" (with mc_samples and seed) gives each '
    "value with its confidence interval."
)


def _hashable(value: Any, what: str) -> None:
    try:
        hash(value)
    except TypeError:
        raise TypeError(
            f"{what} must be hashable (text, a number, a tuple), got "
            f"{value!r}."
        ) from None


class Leg:
    """One way of operating, for a stretch of a
    [`Campaign`][repyability.Campaign]: a mission flown a number of
    times, or a diagram operated for a period.

    Every mission of a leg is flown whatever has failed, and each
    component's clock runs through all of them: a leg of ``count``
    missions of ``T`` hours ages each unit fitted ``count * T`` hours,
    and a period of ``duration`` at ``duty`` ages it ``duty *
    duration``. A mission succeeds as a
    [`PhasedMission`][repyability.PhasedMission] does, each phase's
    diagram working at the phase's end; a period is one mission of one
    phase. In a campaign that holds for every component of the
    campaign, not only the leg's: a component this leg's diagrams do not
    use still ages through the leg, can fail in it and, if the leg draws
    on the stock, is swapped in it. See the
    [campaigns guide](../guide/campaigns.md).

    Parameters
    ----------
    name : Hashable
        The leg's name, distinct in its campaign.
    operation : PhasedMission or NonRepairableRBD
        A mission, flown ``count`` times, or a diagram, operated for
        ``duration``. A mission is one built from a diagram for each
        phase, with no block on standby or guaranteed, no life that
        changes by phase (a model or covariates of the phases' own are
        taken where they are the same in every phase), no block used by
        its demands, no repair during its phases and no common-cause
        group; a diagram has no common-cause group. Each component's
        model is a life (not a probability of failing on demand).
    count : int, optional
        For a mission: how many times it is flown, by default 1.
    every : float, optional
        For a mission: the time from one mission's start to the next's,
        at least the mission's duration, which it is by default. It sets
        only the time the leg takes (``elapsed``): a component does not
        age between missions.
    duration : float, optional
        For a diagram: how long the period is (positive and finite).
    duty : float, optional
        For a diagram: the share of the period it operates for, above 0
        and at most 1, by default 1.
    spares : bool, optional
        Whether the leg draws on the campaign's stock, by default True:
        failed components are swapped for new ones, each taking one of
        its part from the stock, before the leg's first mission and
        after each of its missions (a period's start and end).
    repair_time : float, optional
        For a mission: repair between the missions, each job taking this
        long. After each mission (and its swap) each member's crew works
        in the window to the next mission's start, ``every`` less the
        mission's duration, on its failed components one job at a time
        (one unfinished from the window before first, then the others in
        the campaign's order), each repaired unit new. A job unfinished
        when the window closes leaves its unit failed for the next
        mission and goes on in the next window; one unfinished at the
        leg's end is dropped. By default None: nothing is repaired.

    Attributes
    ----------
    name, operation, spares, repair_time
        As given.
    count : int
        The missions flown (1 for a period).
    phases : list
        One mission's phases, each a ``(name, operating time, rbd)``; a
        period's one phase is named as the leg.
    mission_time : float
        One mission's operating time.
    operating_time : float
        The leg's operating time: ``count * mission_time``.
    elapsed : float
        The time the leg takes: ``count * every``, or a period's
        ``duration``.
    components : dict
        Each component's model, by node name, in order of first use.

    Raises
    ------
    TypeError
        If ``operation`` is neither a ``PhasedMission`` nor a
        ``NonRepairableRBD``, ``spares`` is not a bool or ``name`` is
        not hashable.
    ValueError
        If an argument of the other kind of leg is given (``duration``
        for a mission, ``count`` for a diagram), a number is out of its
        range, or the mission or diagram is one a leg does not take.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import Leg, NonRepairableRBD, PhasedMission
    >>> pump = surv.Weibull.from_params([900.0, 1.8])
    >>> line = NonRepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": pump, "b": pump},
    ... )
    >>> run = PhasedMission([("run", 8.0, line)])
    >>> Leg("week", run, count=5, every=24.0).operating_time
    40.0
    >>> Leg("season", line, duration=2000.0, duty=0.5).operating_time
    1000.0
    """

    def __init__(
        self,
        name: Hashable,
        operation: Any,
        *,
        count: Optional[int] = None,
        every: Optional[float] = None,
        duration: Optional[float] = None,
        duty: Optional[float] = None,
        spares: bool = True,
        repair_time: Optional[float] = None,
    ):
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD
        from repyability.rbd.phased_mission import PhasedMission

        _hashable(name, "A leg's name")
        if not isinstance(spares, bool):
            raise TypeError(
                f"Leg {name!r}: spares must be True or False, got {spares!r}."
            )
        self.name, self.operation, self.spares = name, operation, spares
        self.components: Dict[Hashable, Any] = {}
        self.repair_time: Optional[float] = None
        if isinstance(operation, PhasedMission):
            self._mission(count, every, duration, duty)
            self._repairs(repair_time)
        elif isinstance(operation, NonRepairableRBD):
            if repair_time is not None:
                raise ValueError(
                    f"Leg {name!r}: repair_time is a mission's (repairs "
                    "between its missions); a period has no missions."
                )
            self._period(count, every, duration, duty)
        else:
            raise TypeError(
                f"Leg {name!r}: the operation must be a PhasedMission (flown "
                "count times) or a NonRepairableRBD (operated for a "
                f"duration), got {type(operation).__name__}."
            )
        self.operating_time = self.count * self.mission_time
        for node, model in self.components.items():
            if (
                model is PerfectUnreliability
                or is_fixed_probability(model)
                or not callable(getattr(model, "sf", None))
            ):
                raise ValueError(
                    f"Leg {name!r}: component {node!r} has no life (a "
                    "probability of failing on demand, or no sf): a "
                    "campaign ages each component through its legs, so "
                    "give it a model of its time to failure."
                )

    def _mission(self, count, every, duration, duty) -> None:
        from repyability.rbd._mission_settings import behaviour

        mission, name = self.operation, self.name
        if duration is not None or duty is not None:
            raise ValueError(
                f"Leg {name!r}: duration and duty are a period's (a "
                "NonRepairableRBD's); a mission is flown count times, "
                "every so often."
            )
        refused = ""
        if mission.repairability:
            refused = "blocks repaired during its phases"
        elif mission.ccf_groups:
            refused = "common-cause groups"
        elif any(
            behaviour(phase.setting(node)).standby
            or not behaviour(phase.setting(node)).spends
            for phase in mission._settings
            for node in mission.components
        ):
            refused = "blocks on standby or guaranteed in a phase"
        if refused:
            raise ValueError(
                f"Leg {name!r}: a mission with {refused} is not taken as a "
                "leg's mission yet: give one built from a diagram for each "
                "phase, PhasedMission([(name, duration, rbd), ...])."
            )
        if any(phase.demands for phase in mission._settings):
            raise ValueError(
                f"Leg {name!r}: a mission that calls on some of its blocks "
                "(a phase's demands) is not taken as a leg's mission yet, "
                "as a campaign ages every component by its operating time: "
                "give one built from a diagram for each phase, "
                "PhasedMission([(name, duration, rbd), ...]), with each "
                "block's life in operating time."
            )
        # Each component's life is the one the mission runs it on: its
        # node's, or the phases' own where every phase sets the same.
        for node in mission.components:
            life = mission._lives[node]
            if len(life.models()) > 1:
                raise ValueError(
                    f"Leg {name!r}: the life of component {node!r} changes "
                    "by phase (a model or covariates of a phase's own), and "
                    "a campaign takes one life for a component through all "
                    "its missions: set the same in every phase. For the "
                    "chance that every mission succeeds with nothing "
                    "swapped, make one mission of them all, "
                    "PhasedMission.from_diagram(rbd, phases), each "
                    "mission's phases after the last one's."
                )
            self.components[node] = life.model
        self.count = whole_number(
            1 if count is None else count, f"Leg {name!r}: count"
        )
        self.phases: List[Tuple[Hashable, float, Any]] = [
            (phase.name, phase.duration, phase.rbd) for phase in mission.phases
        ]
        self.mission_time = float(mission.duration)
        if not self.mission_time > 0.0:
            raise ValueError(
                f"Leg {name!r}: the mission has no duration, so the leg "
                "takes no time."
            )
        if every is None:
            every = self.mission_time
        elif not (is_number(every) and self.mission_time <= every < math.inf):
            raise ValueError(
                f"Leg {name!r}: every must be a finite number, at least the "
                f"mission's duration ({self.mission_time:g}), got {every!r}."
            )
        self.every = float(every)
        self.duty: Optional[float] = None
        self.elapsed = self.count * self.every

    def _repairs(self, repair_time) -> None:
        if repair_time is None:
            return
        name = self.name
        hours = number_or_nan(repair_time)
        if not 0.0 < hours < math.inf:
            raise ValueError(
                f"Leg {name!r}: repair_time must be a positive, finite "
                f"number, got {repair_time!r}."
            )
        if not self.every > self.mission_time:
            raise ValueError(
                f"Leg {name!r}: there is no time between the missions to "
                "repair in: give every, the time from one mission's start "
                "to the next's, more than the mission's "
                f"{self.mission_time:g}."
            )
        self.repair_time = hours

    def _period(self, count, every, duration, duty) -> None:
        rbd, name = self.operation, self.name
        if count is not None or every is not None:
            raise ValueError(
                f"Leg {name!r}: count and every are a mission's (a "
                "PhasedMission's); a diagram is operated for a duration, "
                "at a duty."
            )
        if rbd.ccf_groups:
            raise ValueError(
                f"Leg {name!r}: a diagram with common-cause groups is not "
                "taken as a leg's yet: give one without them."
            )
        length = number_or_nan(duration)
        if not 0.0 < length < math.inf:
            raise ValueError(
                f"Leg {name!r}: duration must be a positive, finite number, "
                f"got {duration!r}."
            )
        share = 1.0 if duty is None else number_or_nan(duty)
        if not 0.0 < share <= 1.0:
            raise ValueError(
                f"Leg {name!r}: duty must be a number above 0 and at most "
                f"1, got {duty!r}."
            )
        self.count = 1
        self.every = self.elapsed = length
        self.duty = share
        self.mission_time = share * length
        self.phases = [(name, self.mission_time, rbd)]
        left_out = {rbd.input_node, rbd.output_node} | rbd._junctions()
        self.components = {
            node: rbd.reliabilities[node]
            for node in rbd._components()
            if node not in left_out
        }

    def __repr__(self) -> str:
        if self.duty is None:
            what = f"{self.count} missions of {self.mission_time:g}"
        else:
            what = f"a period of {self.elapsed:g} at duty {self.duty:g}"
        repairs = (
            ""
            if self.repair_time is None
            else f", repairing {self.repair_time:g} a job"
        )
        return (
            f"Leg({self.name!r}: {what}, "
            f"{'drawing' if self.spares else 'not drawing'} on the stock"
            f"{repairs})"
        )


def _state(member: Hashable, node: Hashable, given: Any) -> NodeState:
    """A component's state at a campaign's start, from an age or a
    ``NodeState`` of an age and whether it is alive."""
    if isinstance(given, NodeState):
        plain = NodeState(age=given.age, alive=given.alive)
        if given != plain:
            raise ValueError(
                f"Member {member!r}, component {node!r}: a campaign takes a "
                "component's age and whether it is alive, "
                f"NodeState(age=..., alive=...), got {given!r}."
            )
        return given
    age = number_or_nan(given)
    if not 0.0 <= age < math.inf:
        raise ValueError(
            f"Member {member!r}, component {node!r}: the state must be an "
            f"age (a finite number, not negative) or a NodeState, got "
            f"{given!r}."
        )
    return NodeState(age=age)


def _handed_on(node: Hashable, before: Any, after: Any) -> str:
    """How to fly the legs before a change of ``node``'s model from
    ``before`` to ``after`` as a campaign of their own, its state handed on
    to the next, as a mission carries an age between two phases' models;
    nothing where no age carries over."""
    from repyability.rbd._mission_settings import _time_ratio

    try:
        ratio = _time_ratio(before, after)
    except ValueError:
        return ""
    rescaled = (
        ""
        if ratio is None
        else f", but the ages of {node!r} times {ratio:.6g}, as the change "
        "rescales its time"
    )
    return (
        ", or make the legs separate campaigns, each started from the state "
        "hand_off gives at the end of the one before (members=state.members, "
        f"stock=state.stock{rescaled})"
    )


@refuse_removed_names
class Campaign:
    """Legs in order, for one or more members, the state at the end of
    one leg being the state the next starts from (UC-77 of the
    maintenance use cases).

    A member is a system of the legs' design: its components are the
    legs' diagrams' nodes, a node name the same component in every leg
    (with the same model). Each starts from its own state, and the stock
    of spare parts is the campaign's. Nothing feeds back: every mission
    of every leg is flown by every member whatever has failed, and a
    failed component stays failed until a leg that draws on the stock
    swaps it. Every component of the campaign is fitted and operating
    in every leg: one that a leg's diagrams do not use still ages
    through that leg, can fail in it and is swapped from the stock in it
    (as a component ages through a phase of a ``PhasedMission`` that
    does not use it). ``hand_off`` gives the state at a leg's end from what
    failed in it. See the [campaigns guide](../guide/campaigns.md).

    Parameters
    ----------
    legs : Sequence[Leg]
        The legs, in order, with distinct names.
    members : Mapping[Hashable, Mapping[Hashable, NodeState or float]]
        Each member's components' states at the start, by member then
        component: an age, or a ``NodeState(age=, alive=)`` (a failed
        component's age is its age when it failed). A component left
        out is new, of age 0: it may be dead on arrival where its life
        gives a chance of it, as one swapped in may; one of any other
        age works. The members are served from the stock in this order.
    stock : Mapping[Hashable, int], optional
        How many of each part are in stock at the start, by part. A part
        left out has none.
    parts : Mapping[Hashable, Hashable], optional
        The part each component is, by component, for those that share
        one (``{"e1": "engine", "e2": "engine"}``). A component left
        out is a part of its own, named as it is.

    Attributes
    ----------
    legs : list
        The legs.
    components : dict
        Each component's model, by name, in order of first use.
    members : dict
        Each member's components' states at the start, every component
        named.
    stock : dict
        The stock at the start, by part, every part named.
    parts : dict
        Each component's part.
    state : CampaignState
        The state at the start.
    unit : str or None
        The unit the components' models are in, None if they name none.

    Raises
    ------
    TypeError
        If a leg is not a ``Leg``, or ``members``, ``stock`` or
        ``parts`` is not a mapping.
    ValueError
        If there is no leg or no member, two legs share a name, a
        component has different models in different legs, a state names
        a component the legs do not use or is not an age or a
        ``NodeState`` of an age and whether it is alive, ``parts`` names
        an unknown component, or ``stock`` an unknown part or a count
        that is not a whole number, at least 0.

    Examples
    --------
    Two pumps, either enough, run 8 hours a day for 5 days and then a
    season at half duty, with one spare pump:

    >>> import surpyval as surv
    >>> from repyability import (
    ...     Campaign, Leg, NonRepairableRBD, PhasedMission
    ... )
    >>> pump = surv.Weibull.from_params([900.0, 1.8])
    >>> line = NonRepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": pump, "b": pump},
    ... )
    >>> campaign = Campaign(
    ...     [
    ...         Leg("week", PhasedMission([("run", 8.0, line)]), count=5),
    ...         Leg("season", line, duration=2000.0, duty=0.5),
    ...     ],
    ...     members={"line 1": {"a": 400.0}},
    ...     stock={"pump": 1},
    ...     parts={"a": "pump", "b": "pump"},
    ... )
    >>> after = campaign.hand_off("week", failed={"line 1": {"b": 12.0}})
    >>> after.members["line 1"]["a"].age, after.members["line 1"]["b"].age
    (440.0, 24.0)
    >>> after.stock
    {'pump': 0}
    """

    def __init__(
        self,
        legs: Sequence[Leg],
        members: Mapping[Hashable, Mapping[Hashable, Any]],
        stock: Optional[Mapping[Hashable, int]] = None,
        parts: Optional[Mapping[Hashable, Hashable]] = None,
    ):
        from repyability.rbd.non_repairable_rbd import NonRepairableRBD

        self.legs: List[Leg] = list(legs)
        if not self.legs:
            raise ValueError("A campaign needs at least one leg.")
        names: set = set()
        self.components: Dict[Hashable, Any] = {}
        for leg in self.legs:
            if not isinstance(leg, Leg):
                raise TypeError(
                    f"Each leg must be a Leg, got {type(leg).__name__}."
                )
            if leg.name in names:
                raise ValueError(f"Two legs are named {leg.name!r}.")
            names.add(leg.name)
            for node, model in leg.components.items():
                known = self.components.setdefault(node, model)
                if not NonRepairableRBD._same_model(known, model):
                    raise ValueError(
                        f"Component {node!r} has a different model in leg "
                        f"{leg.name!r} than in the legs before it. A "
                        "campaign takes one lifetime model for a component "
                        "through all its legs (covariates or a life that "
                        "change by leg are a later step). Give "
                        f"{node!r} the same model in every leg's "
                        f"operation{_handed_on(node, known, model)}."
                    )
        self.unit: Optional[str] = diagram_unit(self.components, "campaign")
        self.parts = self._parts(parts)
        self.members = self._members(members)
        self.stock = self._stock(stock)
        # The places, in the order they are served from the stock.
        self._places: List[Place] = [
            (member, node)
            for member in self.members
            for node in self.components
        ]

    def _parts(self, parts) -> Dict[Hashable, Hashable]:
        if parts is None:
            parts = {}
        if not isinstance(parts, Mapping):
            raise TypeError(
                "parts must be a mapping of each component to its part, "
                f"got {type(parts).__name__}."
            )
        for node, part in parts.items():
            if node not in self.components:
                raise ValueError(
                    f"parts names {node!r}, which is not a component of the "
                    f"legs: they are {list(self.components)!r}."
                )
            _hashable(part, f"The part of component {node!r}")
        return {node: parts.get(node, node) for node in self.components}

    def _members(self, members) -> Dict[Hashable, Dict[Hashable, NodeState]]:
        if not isinstance(members, Mapping):
            raise TypeError(
                "members must be a mapping of each member to its "
                "components' states ({member: {component: age}}), got "
                f"{type(members).__name__}."
            )
        if not members:
            raise ValueError("A campaign needs at least one member.")
        out: Dict[Hashable, Dict[Hashable, NodeState]] = {}
        for member, states in members.items():
            if not isinstance(states, Mapping):
                raise TypeError(
                    f"Member {member!r}: the states must be a mapping of "
                    "component to age or NodeState ({} for a new member), "
                    f"got {type(states).__name__}."
                )
            for node in states:
                if node not in self.components:
                    raise ValueError(
                        f"Member {member!r} has a state for {node!r}, which "
                        "is not a component of the legs: they are "
                        f"{list(self.components)!r}."
                    )
            out[member] = {
                node: _state(member, node, states.get(node, 0.0))
                for node in self.components
            }
        return out

    def _stock(self, stock) -> Dict[Hashable, int]:
        known = list(dict.fromkeys(self.parts.values()))
        if stock is None:
            stock = {}
        if not isinstance(stock, Mapping):
            raise TypeError(
                "stock must be a mapping of each part to how many are "
                f"held, got {type(stock).__name__}."
            )
        for part, held in stock.items():
            if part not in known:
                raise ValueError(
                    f"stock names {part!r}, which is no component's part: "
                    f"the parts are {known!r} (parts= says which "
                    "components share one)."
                )
            whole_number(held, f"The stock of part {part!r}", minimum=0)
        return {part: int(stock.get(part, 0)) for part in known}

    @property
    def state(self) -> CampaignState:
        """The state at the campaign's start: its members' components'
        states and its stock, at no operating or elapsed time."""
        return stamp_unit(
            CampaignState(
                {m: dict(states) for m, states in self.members.items()},
                dict(self.stock),
                0.0,
                0.0,
            ),
            self.unit,
        )

    def _leg(self, leg: Hashable) -> int:
        """The number of the leg named ``leg``."""
        for index, known in enumerate(self.legs):
            if known.name == leg:
                return index
        raise ValueError(
            f"{leg!r} is not a leg of the campaign: they are "
            f"{[known.name for known in self.legs]!r}."
        )

    def _fleet(self, state: CampaignState, size: int = 1) -> Fleet:
        """``size`` campaigns at ``state``: each unit fitted when its age
        says, a failed one failing at the state's time."""
        now = float(state.operated)
        fails: Dict[Place, np.ndarray] = {}
        fitted: Dict[Place, np.ndarray] = {}
        for member, node in self._places:
            unit = state.members[member][node]
            fitted[member, node] = np.full(size, now - unit.age)
            fails[member, node] = np.full(
                size, math.inf if unit.alive else now
            )
        stock = {
            part: np.full(size, held, dtype=int)
            for part, held in state.stock.items()
        }
        return Fleet(fails, fitted, stock, now, float(state.elapsed))

    def _checked_state(self, state: Any) -> CampaignState:
        """``state``, if it is one of this campaign's: every member's
        every component, and every part."""
        if not isinstance(state, CampaignState):
            raise TypeError(
                "state must be a CampaignState (the campaign's state, or "
                f"one hand_off returned), got {type(state).__name__}."
            )
        if list(state.members) != list(self.members) or any(
            list(states) != list(self.components)
            for states in state.members.values()
        ):
            raise ValueError(
                "state is not this campaign's: it must name the members "
                f"{list(self.members)!r}, each with the components "
                f"{list(self.components)!r}."
            )
        if list(state.stock) != list(self.stock):
            raise ValueError(
                "state is not this campaign's: its stock must name the "
                f"parts {list(self.stock)!r}."
            )
        return state

    def hand_off(
        self,
        leg: Hashable,
        failed: Optional[Mapping[Hashable, Mapping[Hashable, Any]]] = None,
        state: Optional[CampaignState] = None,
    ) -> CampaignState:
        """The state at the end of a leg, from the state at its start and
        what failed in it: the state the next leg starts from.

        Every unit fitted ages the leg's operating time, or to when it
        failed; a failed component stays failed, unless the leg draws on
        the stock (``Leg(spares=True)``), which swaps it for a new one,
        taking one of its part, before the first mission and after each
        mission, while the stock lasts (the members, and a member's
        components, served in the campaign's order), or the leg repairs
        (``Leg(repair_time=...)``), which renews it once its job is done
        in a window between the missions. With several
        missions in the leg a place can fail more than once.

        Parameters
        ----------
        leg : Hashable
            The leg's name.
        failed : Mapping[Hashable, Mapping[Hashable, float or list]], optional
            What failed in the leg, by member then component: the
            operating time into the leg at which the unit fitted failed
            (above 0, at most the leg's operating time), or a list of
            them, in order, where units swapped in failed too. None, the
            default, if nothing failed.
        state : CampaignState, optional
            The state at the leg's start: for the campaign's first leg
            its own ``state`` by default, and for a later leg the state
            this method gave for the leg before.

        Returns
        -------
        CampaignState
            The members' components' states, the stock, and the
            operating and elapsed time at the leg's end.

        Raises
        ------
        ValueError
            If ``leg`` is not a leg of the campaign, a later leg is
            given no ``state``, ``state`` is not this campaign's,
            ``failed`` names an unknown member or component or a time
            outside the leg, or a failure listed could not have
            happened (the component was failed already, with no part in
            stock to swap it, or with no swap since its last failure).
        TypeError
            If ``failed`` is not a mapping of mappings, or ``state`` not
            a ``CampaignState``.
        """
        index = self._leg(leg)
        if state is None:
            if index:
                raise ValueError(
                    f"Leg {leg!r} is not the campaign's first: give the "
                    "state at its start, state=, as hand_off returned it "
                    f"for leg {self.legs[index - 1].name!r}."
                )
            state = self.state
        fleet = self._fleet(self._checked_state(state))
        begun = fleet.now
        times = self._failure_times(self.legs[index], failed)
        for place, listed in times.items():
            if fleet.failed(place)[0]:
                # Fitted by a swap, if at all.
                continue
            fleet.fails[place][0] = begun + listed.pop(0)

        def renew(place: Place, which: np.ndarray, now: float) -> np.ndarray:
            listed = times.get(place)
            if not listed:
                return np.full(which.size, math.inf)
            at = begun + listed.pop(0)
            if not at > now:
                self._refuse_failure(place, at - begun, "it was failed then")
            return np.full(which.size, at - now)

        _campaign_play.play(
            self.legs[index], fleet, self._places, self.parts, renew
        )
        for place, listed in times.items():
            if listed:
                self._refuse_failure(
                    place,
                    listed[0],
                    "it was failed then, with no part in stock (or no swap "
                    "since) to fit a new unit"
                    + (
                        ", and no repair done since"
                        if self.legs[index].repair_time is not None
                        else ""
                    ),
                )
        members = {
            member: {
                node: NodeState(
                    age=float(fleet.age((member, node))[0]),
                    alive=not fleet.failed((member, node))[0],
                )
                for node in self.components
            }
            for member in self.members
        }
        stock = {part: int(left[0]) for part, left in fleet.stock.items()}
        return stamp_unit(
            CampaignState(members, stock, fleet.now, fleet.elapsed), self.unit
        )

    @staticmethod
    def _refuse_failure(place: Place, time: float, why: str) -> None:
        member, node = place
        raise ValueError(
            f"failed lists a failure of component {node!r} of member "
            f"{member!r} at {time:g} into the leg, which could not have "
            f"happened: {why}."
        )

    def _failure_times(self, leg: Leg, failed) -> Dict[Place, List[float]]:
        """``failed`` (see ``hand_off``) as each place's failures' times
        into the leg, in order, checked."""
        if failed is None:
            return {}
        if not isinstance(failed, Mapping):
            raise TypeError(
                "failed must be a mapping of member to its components' "
                "failure times ({member: {component: time}}), got "
                f"{type(failed).__name__}."
            )
        out: Dict[Place, List[float]] = {}
        for member, by_node in failed.items():
            if member not in self.members:
                raise ValueError(
                    f"failed names {member!r}, which is not a member of "
                    f"the campaign: they are {list(self.members)!r}."
                )
            if not isinstance(by_node, Mapping):
                raise TypeError(
                    f"failed, member {member!r}: give a mapping of "
                    "component to failure time, got "
                    f"{type(by_node).__name__}."
                )
            for node, given in by_node.items():
                if node not in self.components:
                    raise ValueError(
                        f"failed, member {member!r}, names {node!r}, which "
                        "is not a component of the legs: they are "
                        f"{list(self.components)!r}."
                    )
                listed = (
                    list(given)
                    if isinstance(given, (list, tuple))
                    else [given]
                )
                times = [number_or_nan(time) for time in listed]
                if (
                    not times
                    or not all(0.0 < t <= leg.operating_time for t in times)
                    or any(b <= a for a, b in zip(times, times[1:]))
                ):
                    raise ValueError(
                        f"failed, member {member!r}, component {node!r}: "
                        "give the operating time into the leg at which it "
                        "failed (above 0, at most the leg's "
                        f"{leg.operating_time:g}), or a list of them, "
                        f"increasing, got {given!r}."
                    )
                out[member, node] = times
        return out

    # ------------------------------------------------------------------
    # The analyses
    # ------------------------------------------------------------------

    def _simulated(
        self, name: str, method: str, mc_samples, seed, confidence
    ) -> Optional[Tuple[_campaign_runs.Runs, float]]:
        """The simulated campaigns ``name`` asks for, with the
        confidence of its intervals; None for ``method="exact"``, which
        takes none of the simulation's options. The same samples and
        seed draw the same campaigns, so ``completion``, ``failures``
        and ``states`` of one seed are of the same campaigns."""
        one_of("method", method, ("exact", "simulate"))
        if method == "exact":
            simulation_options(
                f"{name}()",
                {
                    "mc_samples": mc_samples,
                    "seed": seed,
                    "confidence": confidence,
                },
            )
            return None
        size = 10_000 if mc_samples is None else mc_samples
        montecarlo.check_count(size, False, "mc_samples", least=2)
        level = 0.95 if confidence is None else confidence
        montecarlo.check_confidence(level)
        seed = checks.seed(seed)
        _campaign_runs.drawable(self)
        return _campaign_runs.simulate(self, int(size), seed), float(level)

    def _swaps(self) -> bool:
        """Whether anything can come back: a leg draws on the stock,
        and there is some, or a leg repairs."""
        return any(leg.repair_time is not None for leg in self.legs) or (
            any(leg.spares for leg in self.legs) and any(self.stock.values())
        )

    def _require_no_swaps(self, instead: str = _SIMULATE) -> None:
        """Refuse the exact completion of a campaign that swaps or
        repairs, pointing to ``instead``."""
        if self._swaps():
            raise NotImplementedError(
                "The completion of a campaign whose legs swap failed "
                "components from the stock or repair them is not worked "
                "out exactly: a component swapped or repaired comes back, "
                "so a phase working at its last occurrence no longer says "
                "it worked at the others. " + instead
            )

    def _require_alone(self, what: str, instead: str = _SIMULATE) -> None:
        """Refuse the exact values ``what`` where the places cannot each
        be worked out alone, pointing to ``instead``."""
        why = _campaign_exact.alone(self)
        if why is not None:
            raise NotImplementedError(
                f"The {what} of a campaign are worked out exactly a place "
                f"(a member's component) at a time, and here {why}. " + instead
            )

    def completion(
        self,
        method: str = "exact",
        mc_samples: Optional[int] = None,
        seed=None,
        confidence: Optional[float] = None,
    ) -> CampaignCompletion:
        """The chance each leg, and the campaign, is completed: every
        mission of the leg succeeding, for each member and for every
        member at once.

        Exact where nothing is swapped or repaired (no leg draws on the
        stock, or there is none, and no leg repairs): a component then
        fails once, so a leg of
        ``count`` missions is its last mission with the others' time
        before it, and the legs so written are one
        [`PhasedMission`][repyability.PhasedMission] with each
        component's life taken from its age. The members are
        independent, so the chance every member completes is the
        product. With swaps or repairs, ``method="simulate"`` plays the
        campaigns out. ``ready`` is the chance each leg's repair windows
        all close with nothing left to repair. See the [campaigns
        guide](../guide/campaigns.md).

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``: ``mc_samples``
            campaigns, each unit's life drawn and the legs played with
            their swaps.
        mc_samples : int, optional
            With ``method="simulate"``: how many campaigns, by default
            10,000.
        seed : int, optional
            With ``method="simulate"``: the seed. The same samples and
            seed give ``completion``, ``failures`` and ``states`` of the
            same campaigns.
        confidence : float, optional
            With ``method="simulate"``: the confidence level of the
            intervals, by default 0.95.

        Returns
        -------
        CampaignCompletion
            For each member and leg, the chance of completing the leg
            (``leg``) and every leg up to it (``through``), and the
            same for every member at once; ``campaign`` is the last.
            Simulated, each with its interval (``intervals``).

        Raises
        ------
        NotImplementedError
            Exact: if a leg swaps failed components from the stock or
            repairs them, or
            the legs' decision diagram is too large
            (``phased_mission.MAX_NODES``). Simulated: if a component's
            model gives no inverse survival or quantile function to
            draw its lives by.
        ValueError
            If ``method`` is not one of the two, a simulation's option
            is given to the exact method, or ``mc_samples`` or
            ``confidence`` is out of range.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import (
        ...     Campaign, Leg, NonRepairableRBD, PhasedMission
        ... )
        >>> pump = surv.Exponential.from_params([0.001])
        >>> line = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": pump, "b": pump},
        ... )
        >>> campaign = Campaign(
        ...     [
        ...         Leg("week", PhasedMission([("run", 8.0, line)]), count=5),
        ...         Leg("season", line, duration=2000.0, duty=0.5),
        ...     ],
        ...     members={"line 1": {}},
        ... )
        >>> done = campaign.completion()
        >>> [round(float(p), 6) for p in done.through["line 1"]]
        [0.998463, 0.581979]
        """
        simulated = self._simulated(
            "completion", method, mc_samples, seed, confidence
        )
        if simulated is not None:
            return self._completion_simulated(*simulated)
        self._require_no_swaps()
        own, through = _campaign_exact.completion(self)
        return stamp_unit(
            CampaignCompletion(
                tuple(leg.name for leg in self.legs),
                own,
                through,
                np.prod(list(own.values()), axis=0),
                np.prod(list(through.values()), axis=0),
                "exact",
                ready={m: np.ones(len(self.legs)) for m in self.members},
            ),
            self.unit,
        )

    def _completion_simulated(
        self, runs: _campaign_runs.Runs, confidence: float
    ) -> CampaignCompletion:
        members = list(self.members)
        legs = range(len(self.legs))
        done = {m: [runs.completed[k][m] for k in legs] for m in members}
        so_far = {
            m: list(np.logical_and.accumulate(done[m], axis=0))
            for m in members
        }

        def every(rows: Dict[Hashable, list]) -> list:
            return [
                np.logical_and.reduce([rows[m][k] for m in members])
                for k in legs
            ]

        chance = _campaign_runs.chance
        own, own_band = _campaign_runs.split(
            {m: chance(done[m], confidence) for m in members}
        )
        through, through_band = _campaign_runs.split(
            {m: chance(so_far[m], confidence) for m in members}
        )
        all_own = chance(every(done), confidence)
        all_through = chance(every(so_far), confidence)
        ready, ready_band = _campaign_runs.split(
            {
                m: chance([runs.ready[k][m] for k in legs], confidence)
                for m in members
            }
        )
        return stamp_unit(
            CampaignCompletion(
                tuple(leg.name for leg in self.legs),
                own,
                through,
                all_own[0],
                all_through[0],
                "simulated",
                {
                    "leg": own_band,
                    "through": through_band,
                    "every_leg": all_own[1:],
                    "every_through": all_through[1:],
                    "ready": ready_band,
                },
                runs.size,
                confidence,
                ready,
            ),
            self.unit,
        )

    def completion_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> CampaignCompletion:
        """``completion``, and how sure each of its chances is: their
        ranges over plausible lives of the components (parameter
        uncertainty).

        A component's life is estimated from data, so its parameters are
        uncertain. Each of the ``n_draws`` draws gives every uncertain
        component a plausible life, in every member and every leg, and
        the campaign's completion is worked out exactly with them: the
        spread of the draws, and its percentiles, say how well each
        chance is known. The draws are a diagram's (see
        [`NonRepairableRBD.sf_uncertainty`][repyability.NonRepairableRBD.sf_uncertainty]
        for what each uncertainty may be). See the [campaigns
        guide](../guide/campaigns.md).

        Parameters
        ----------
        uncertainty : dict, optional
            ``{component or tuple of components: uncertainty}``: each
            one's is ``"fit"`` (drawn from its surpyval fit's parameter
            covariance, or a Bayesian fit's posterior), ``{parameter:
            distribution}`` or a list of lives; components given together
            in a tuple share one model, and so its draws. The others keep
            their lives. By default, every life that is a surpyval fit is
            drawn, once for all the components that hold it.
        n_draws : int, optional
            The number of draws, by default 1000: the campaign is worked
            out once for each.
        seed : int, optional
            Seed for the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"``, from the points of
            a scrambled Sobol sequence, which shrinks the error of the
            summaries for the same number of draws.

        Returns
        -------
        CampaignCompletion
            As ``completion`` gives it, with the ranges as its
            ``uncertainty``: ``"leg"``, ``"through"``, ``"every_leg"`` and
            ``"every_through"``, laid out as the values are, an
            [`UncertaintyResult`][repyability.UncertaintyResult] by leg in
            place of each array.

        Raises
        ------
        ValueError
            If ``uncertainty`` names an unknown component, or one twice,
            or components of different models together; if none is given
            and no life is a fit (``routes.Refused``); if a life's
            uncertainty cannot be drawn; or if ``n_draws`` or
            ``sampling`` is invalid.
        NotImplementedError
            As ``completion`` refuses its exact values.

        Examples
        --------
        One pump, fitted to 40 failures at a mean life of 1,000 h, run 8 h
        a day for 5 days: ``R = exp(-40 rate)``.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import (
        ...     Campaign, Leg, NonRepairableRBD, PhasedMission
        ... )
        >>> lives = -np.log(1 - (np.arange(40) + 0.5) / 40)
        >>> pump = surv.Exponential.fit(1000 * lives / lives.mean())
        >>> one = NonRepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
        >>> campaign = Campaign(
        ...     [Leg("week", PhasedMission([("run", 8.0, one)]), count=5)],
        ...     members={"line 1": {}},
        ... )
        >>> done = campaign.completion_uncertainty(sampling="sobol", seed=0)
        >>> round(float(done.leg["line 1"][0]), 4)
        0.9608
        >>> lower, upper = done.uncertainty["leg"]["line 1"].interval(0.9)
        >>> round(float(lower[0]), 2), round(float(upper[0]), 2)
        (0.95, 0.97)
        """
        self._require_no_swaps(_mission_uncertainty.SIMULATE_DRAWS)
        return _mission_uncertainty.campaign_range(
            self,
            Campaign.completion,
            ("leg", "through", "every_leg", "every_through"),
            uncertainty,
            n_draws,
            seed,
            sampling,
        )

    def missions_completed(
        self,
        method: str = "exact",
        mc_samples: Optional[int] = None,
        seed=None,
        confidence: Optional[float] = None,
    ) -> CampaignMissions:
        """The expected number of each leg's missions that each member
        completes (the mission succeeding), and over every member.

        Every mission is flown whatever has failed, so the expected
        count is the sum of each mission's chance of succeeding. Exact
        where the places (each member's components) are each their own
        affair, as for ``failures``: at each mission's start each
        place's unit is new at one of the swaps or repairs before it (or
        the one the campaign started with), or failed, with chances
        carried from mission to mission, and the mission's chance is
        that of a [`PhasedMission`][repyability.PhasedMission] whose
        components' lives are those mixtures, the places independent.
        Otherwise ``method="simulate"`` counts them in the campaigns
        played out. See the [campaigns guide](../guide/campaigns.md).

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``.
        mc_samples : int, optional
            With ``method="simulate"``: how many campaigns, by default
            10,000.
        seed : int, optional
            With ``method="simulate"``: the seed. The same samples and
            seed give the other analyses' values of the same campaigns.
        confidence : float, optional
            With ``method="simulate"``: the confidence level of the
            intervals, by default 0.95.

        Returns
        -------
        CampaignMissions
            By leg: the missions flown, each member's expected missions
            completed and their sum over the members. Simulated, each
            with its interval (``intervals``).

        Raises
        ------
        NotImplementedError
            Exact: as ``failures`` refuses (a part in stock fitted at
            several places, or repairs that can overrun their window).
            Simulated: if a component's model gives no inverse survival
            or quantile function.
        ValueError
            If ``method`` is not one of the two, a simulation's option
            is given to the exact method, or ``mc_samples`` or
            ``confidence`` is out of range.

        Examples
        --------
        One exponential unit flown 10 times for 8 hours: mission ``k``
        succeeds with ``exp(-0.008 k)``.

        >>> import surpyval as surv
        >>> from repyability import (
        ...     Campaign, Leg, NonRepairableRBD, PhasedMission
        ... )
        >>> unit = surv.Exponential.from_params([0.001])
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> campaign = Campaign(
        ...     [Leg("week", PhasedMission([("run", 8.0, one)]), count=10)],
        ...     members={"line 1": {}},
        ... )
        >>> done = campaign.missions_completed()
        >>> round(float(done.completed["line 1"][0]), 6)
        9.572066
        """
        simulated = self._simulated(
            "missions_completed", method, mc_samples, seed, confidence
        )
        names = tuple(leg.name for leg in self.legs)
        counts = tuple(leg.count for leg in self.legs)
        if simulated is not None:
            runs, level = simulated
            legs = range(len(self.legs))
            mean, split = _campaign_runs.mean, _campaign_runs.split
            completed, band = split(
                {
                    m: mean([runs.flown[k][m] for k in legs], level)
                    for m in self.members
                }
            )
            every = mean(
                [np.sum(list(runs.flown[k].values()), axis=0) for k in legs],
                level,
            )
            return stamp_unit(
                CampaignMissions(
                    names,
                    counts,
                    completed,
                    every[0],
                    "simulated",
                    {"completed": band, "every": (every[1], every[2])},
                    runs.size,
                    level,
                ),
                self.unit,
            )
        self._require_alone("expected missions completed")
        completed = _campaign_exact.missions(self)
        return stamp_unit(
            CampaignMissions(
                names,
                counts,
                completed,
                np.sum(list(completed.values()), axis=0),
                "exact",
            ),
            self.unit,
        )

    def missions_completed_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> CampaignMissions:
        """``missions_completed``, and how sure each expected count is:
        their ranges over plausible lives of the components, drawn as
        [`completion_uncertainty`][repyability.Campaign.completion_uncertainty]
        draws them.

        Parameters
        ----------
        uncertainty : dict, optional
            As for ``completion_uncertainty``.
        n_draws, seed, sampling : optional
            As for ``completion_uncertainty``.

        Returns
        -------
        CampaignMissions
            As ``missions_completed`` gives it, with the ranges as its
            ``uncertainty``: ``"completed"`` and ``"every"``, laid out as
            the values are, an
            [`UncertaintyResult`][repyability.UncertaintyResult] by leg in
            place of each array.

        Raises
        ------
        ValueError
            As for ``completion_uncertainty``.
        NotImplementedError
            As ``missions_completed`` refuses its exact values.

        Examples
        --------
        One unit fitted to 40 failures at a mean life of 1,000 h, flown 10
        times for 8 h: mission ``k`` succeeds with ``exp(-8 k rate)``.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import (
        ...     Campaign, Leg, NonRepairableRBD, PhasedMission
        ... )
        >>> lives = -np.log(1 - (np.arange(40) + 0.5) / 40)
        >>> unit = surv.Exponential.fit(1000 * lives / lives.mean())
        >>> one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
        >>> campaign = Campaign(
        ...     [Leg("week", PhasedMission([("run", 8.0, one)]), count=10)],
        ...     members={"line 1": {}},
        ... )
        >>> done = campaign.missions_completed_uncertainty(
        ...     n_draws=256, sampling="sobol", seed=0
        ... )
        >>> round(float(done.every[0]), 2)
        9.57
        >>> lower, upper = done.uncertainty["every"].interval(0.9)
        >>> round(float(lower[0]), 2), round(float(upper[0]), 2)
        (9.45, 9.67)
        """
        self._require_alone(
            "expected missions completed", _mission_uncertainty.SIMULATE_DRAWS
        )
        return _mission_uncertainty.campaign_range(
            self,
            Campaign.missions_completed,
            ("completed", "every"),
            uncertainty,
            n_draws,
            seed,
            sampling,
        )

    def _by_part(self, values: Dict[Place, np.ndarray]) -> Dict:
        """Each part's sum of its places' ``values``."""
        out: Dict[Hashable, Any] = {
            part: np.zeros(len(self.legs)) for part in self.stock
        }
        for (_, node), value in values.items():
            out[self.parts[node]] = out[self.parts[node]] + value
        return out

    def _by_member(self, values: Dict[Place, Any]) -> Dict:
        """``values`` by member then component."""
        return {
            member: {node: values[member, node] for node in self.components}
            for member in self.members
        }

    def failures(
        self,
        method: str = "exact",
        mc_samples: Optional[int] = None,
        seed=None,
        confidence: Optional[float] = None,
    ) -> CampaignFailures:
        """The expected failures of each component in each leg, and so
        the demands on each part, and the units taken from the stock.

        Exact a place (a member's component) at a time: every mission is
        flown whatever fails, so a place whose part is never swapped, or
        is fitted nowhere else, depends on nothing but itself, and the
        chances of which unit is fitted there, and of the stock left,
        are carried from mission to mission. With nothing swapped a
        component's expected failures in a leg are ``[F(a + t1) - F(a +
        t0)] / R(a)``, from its age ``a``. A unit dead on arrival is a
        failure in the leg that fits it (one new as the campaign starts,
        in the first). Places that share a part in stock are simulated
        (``method="simulate"``). See the [campaigns
        guide](../guide/campaigns.md).

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``.
        mc_samples : int, optional
            With ``method="simulate"``: how many campaigns, by default
            10,000.
        seed : int, optional
            With ``method="simulate"``: the seed.
        confidence : float, optional
            With ``method="simulate"``: the confidence level of the
            intervals, by default 0.95.

        Returns
        -------
        CampaignFailures
            By leg: each member's components' expected failures, each
            part's expected demands, and the expected units issued.
            Simulated, each with its interval (``intervals``).

        Raises
        ------
        NotImplementedError
            Exact: if a part in stock that a leg swaps is fitted at
            several places (two components of a member, or one of
            several members). Simulated: if a component's model gives
            no inverse survival or quantile function.
        ValueError
            If ``method`` is not one of the two, a simulation's option
            is given to the exact method, or ``mc_samples`` or
            ``confidence`` is out of range.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import Campaign, Leg, NonRepairableRBD
        >>> pump = surv.Exponential.from_params([0.001])
        >>> line = NonRepairableRBD(
        ...     [("s", "a"), ("a", "t")], {"a": pump}
        ... )
        >>> campaign = Campaign(
        ...     [Leg("one", line, duration=100.0),
        ...      Leg("two", line, duration=100.0)],
        ...     members={"line 1": {}},
        ...     stock={"a": 1},
        ... )
        >>> found = campaign.failures()
        >>> [round(float(n), 6) for n in found.failures["line 1"]["a"]]
        [0.095163, 0.095163]
        >>> [round(float(n), 6) for n in found.issued["a"]]
        [0.095163, 0.086107]
        """
        simulated = self._simulated(
            "failures", method, mc_samples, seed, confidence
        )
        if simulated is not None:
            return self._failures_simulated(*simulated)
        self._require_alone("expected failures")
        lines = _campaign_exact.lines(self)
        failures = {place: line.failures for place, line in lines.items()}
        issued = {place: line.issued for place, line in lines.items()}
        return stamp_unit(
            CampaignFailures(
                tuple(leg.name for leg in self.legs),
                self._by_member(failures),
                self._by_part(failures),
                self._by_part(issued),
                "exact",
            ),
            self.unit,
        )

    def failures_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> CampaignFailures:
        """``failures``, and how sure each expected number of failures, of
        demands and of units issued is: their ranges over plausible lives
        of the components, drawn as
        [`completion_uncertainty`][repyability.Campaign.completion_uncertainty]
        draws them.

        Parameters
        ----------
        uncertainty : dict, optional
            As for ``completion_uncertainty``.
        n_draws, seed, sampling : optional
            As for ``completion_uncertainty``.

        Returns
        -------
        CampaignFailures
            As ``failures`` gives it, with the ranges as its
            ``uncertainty``: ``"failures"``, ``"demands"`` and
            ``"issued"``, laid out as the values are, an
            [`UncertaintyResult`][repyability.UncertaintyResult] by leg in
            place of each array.

        Raises
        ------
        ValueError
            As for ``completion_uncertainty``.
        NotImplementedError
            As ``failures`` refuses its exact values.

        Examples
        --------
        One pump fitted to 40 failures at a mean life of 1,000 h, run for
        100 h with no spare: it fails with ``1 - exp(-100 rate)``.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import Campaign, Leg, NonRepairableRBD
        >>> lives = -np.log(1 - (np.arange(40) + 0.5) / 40)
        >>> pump = surv.Exponential.fit(1000 * lives / lives.mean())
        >>> line = NonRepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
        >>> campaign = Campaign(
        ...     [Leg("run", line, duration=100.0)], members={"line 1": {}}
        ... )
        >>> found = campaign.failures_uncertainty(sampling="sobol", seed=0)
        >>> round(float(found.demands["p"][0]), 4)
        0.0952
        >>> lower, upper = found.uncertainty["demands"]["p"].interval(0.9)
        >>> round(float(lower[0]), 2), round(float(upper[0]), 2)
        (0.07, 0.12)
        """
        self._require_alone(
            "expected failures", _mission_uncertainty.SIMULATE_DRAWS
        )
        return _mission_uncertainty.campaign_range(
            self,
            Campaign.failures,
            ("failures", "demands", "issued"),
            uncertainty,
            n_draws,
            seed,
            sampling,
        )

    def _places_of(self, part: Hashable) -> List[Place]:
        return [
            place for place in self._places if self.parts[place[1]] == part
        ]

    def _failures_simulated(
        self, runs: _campaign_runs.Runs, confidence: float
    ) -> CampaignFailures:
        legs = range(len(self.legs))
        mean, split = _campaign_runs.mean, _campaign_runs.split
        failures, failures_band = split(
            {
                place: mean(
                    [runs.failures[k][place] for k in legs], confidence
                )
                for place in self._places
            }
        )
        demands, demands_band = split(
            {
                part: mean(
                    [
                        np.sum(
                            [
                                runs.failures[k][p]
                                for p in self._places_of(part)
                            ],
                            axis=0,
                        )
                        for k in legs
                    ],
                    confidence,
                )
                for part in self.stock
            }
        )
        issued, issued_band = split(
            {
                part: mean([runs.issued[k][part] for k in legs], confidence)
                for part in self.stock
            }
        )
        return stamp_unit(
            CampaignFailures(
                tuple(leg.name for leg in self.legs),
                self._by_member(failures),
                demands,
                issued,
                "simulated",
                {
                    "failures": self._by_member(failures_band),
                    "demands": demands_band,
                    "issued": issued_band,
                },
                runs.size,
                confidence,
            ),
            self.unit,
        )

    def states(
        self,
        method: str = "exact",
        mc_samples: Optional[int] = None,
        seed=None,
        confidence: Optional[float] = None,
    ) -> CampaignStates:
        """The state at the end of each leg, as chances and expected
        values: each component's chance of being failed and the age of
        the unit fitted, the stock left, and the operating and elapsed
        time.

        Exact a place at a time, as ``failures`` is. With nothing
        swapped, a component of age ``a`` at the start is failed at a
        leg's end, ``t`` operating hours in, with ``[F(a + t) - F(a)] /
        R(a)`` (a new one with ``F(t)``), and is ``a + t`` old if not. To
        hand a leg's end on from what did fail in it, see ``hand_off``.

        Parameters
        ----------
        method : str, optional
            ``"exact"`` (the default) or ``"simulate"``.
        mc_samples : int, optional
            With ``method="simulate"``: how many campaigns, by default
            10,000.
        seed : int, optional
            With ``method="simulate"``: the seed.
        confidence : float, optional
            With ``method="simulate"``: the confidence level of the
            intervals, by default 0.95.

        Returns
        -------
        CampaignStates
            By leg: the operating and elapsed time at its end, each
            member's components' chances of being failed and mean ages,
            and each part's stock left (its mean, and the chance of
            each count). Simulated, each with its interval
            (``intervals``), but the stock's distribution, which is the
            campaigns' shares.

        Raises
        ------
        NotImplementedError
            Exact: if a part in stock that a leg swaps is fitted at
            several places. Simulated: if a component's model gives
            no inverse survival or quantile function.
        ValueError
            If ``method`` is not one of the two, a simulation's option
            is given to the exact method, or ``mc_samples`` or
            ``confidence`` is out of range.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import Campaign, Leg, NonRepairableRBD
        >>> pump = surv.Exponential.from_params([0.001])
        >>> line = NonRepairableRBD(
        ...     [("s", "a"), ("a", "t")], {"a": pump}
        ... )
        >>> campaign = Campaign(
        ...     [Leg("one", line, duration=100.0),
        ...      Leg("two", line, duration=100.0)],
        ...     members={"line 1": {"a": 50.0}},
        ...     stock={"a": 1},
        ... )
        >>> at = campaign.states()
        >>> [round(float(p), 6) for p in at.failed["line 1"]["a"]]
        [0.0, 0.009056]
        >>> [round(float(n), 6) for n in at.stock["a"]]
        [0.904837, 0.818731]
        """
        simulated = self._simulated(
            "states", method, mc_samples, seed, confidence
        )
        if simulated is not None:
            return self._states_simulated(*simulated)
        self._require_alone("states")
        lines = _campaign_exact.lines(self)
        swapped = any(leg.spares for leg in self.legs)
        count = len(self.legs)
        distribution: Dict[Hashable, np.ndarray] = {}
        for part, held in self.stock.items():
            fitted = self._places_of(part)
            if swapped and held and len(fitted) == 1:
                distribution[part] = lines[fitted[0]].stock
            else:
                distribution[part] = np.zeros((count, held + 1))
                distribution[part][:, held] = 1.0
        return stamp_unit(
            CampaignStates(
                tuple(leg.name for leg in self.legs),
                np.cumsum([leg.operating_time for leg in self.legs]),
                np.cumsum([leg.elapsed for leg in self.legs]),
                self._by_member({p: line.failed for p, line in lines.items()}),
                self._by_member({p: line.age for p, line in lines.items()}),
                {
                    part: rows @ np.arange(rows.shape[1])
                    for part, rows in distribution.items()
                },
                distribution,
                "exact",
            ),
            self.unit,
        )

    def _states_simulated(
        self, runs: _campaign_runs.Runs, confidence: float
    ) -> CampaignStates:
        legs = range(len(self.legs))
        mean, split = _campaign_runs.mean, _campaign_runs.split
        failed, failed_band = split(
            {
                place: _campaign_runs.chance(
                    [runs.failed[k][place] for k in legs], confidence
                )
                for place in self._places
            }
        )
        age, age_band = split(
            {
                place: mean([runs.age[k][place] for k in legs], confidence)
                for place in self._places
            }
        )
        stock, stock_band = split(
            {
                part: mean([runs.stock[k][part] for k in legs], confidence)
                for part in self.stock
            }
        )
        distribution = {
            part: np.array(
                [
                    np.bincount(runs.stock[k][part], minlength=held + 1)
                    / runs.size
                    for k in legs
                ]
            )
            for part, held in self.stock.items()
        }
        return stamp_unit(
            CampaignStates(
                tuple(leg.name for leg in self.legs),
                np.cumsum([leg.operating_time for leg in self.legs]),
                np.cumsum([leg.elapsed for leg in self.legs]),
                self._by_member(failed),
                self._by_member(age),
                stock,
                distribution,
                "simulated",
                {
                    "failed": self._by_member(failed_band),
                    "age": self._by_member(age_band),
                    "stock": stock_band,
                },
                runs.size,
                confidence,
            ),
            self.unit,
        )

    def analysis_routes(self) -> routes.AnalysisRoutes:
        """How each analysis of the campaign is computed, found without
        running it: exactly, from draws of the lives' parameters (the
        ranges over their uncertainty), or not at all.

        Returns
        -------
        AnalysisRoutes
            For each public analysis, by method name: its ``route``
            (``"exact"``, ``"simulated"`` for the ranges, or
            ``"refused"``), the ``reason`` (a refusal's is the message
            the method raises) and the components that decide it (see
            [`AnalysisRoute`][repyability.AnalysisRoute]).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import Campaign, Leg, NonRepairableRBD
        >>> pump = surv.Exponential.from_params([0.001])
        >>> line = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": pump, "b": pump},
        ... )
        >>> campaign = Campaign(
        ...     [Leg("one", line, duration=100.0)],
        ...     members={"line 1": {}},
        ...     stock={"pump": 1},
        ...     parts={"a": "pump", "b": "pump"},
        ... )
        >>> report = campaign.analysis_routes()
        >>> report["completion"].route, report["hand_off"].route
        ('refused', 'exact')
        """
        r = routes
        out = r.AnalysisRoutes()
        out["hand_off"] = r.AnalysisRoute(
            r.EXACT,
            "The leg played once, with the failures given: each unit's "
            "age, the swaps, the repairs between missions and the stock.",
        )
        refused = r.refusal(self._require_no_swaps) or r.refusal(
            lambda: _campaign_exact.completion(self)
        )
        out["completion"] = (
            r.AnalysisRoute(r.REFUSED, refused)
            if refused
            else r.AnalysisRoute(
                r.EXACT,
                "Each leg as its last mission with the others' time before "
                "it, the legs one phased mission from the components' "
                "ages; the members independent.",
            )
        )
        for name, what in (
            ("failures", "expected failures"),
            ("states", "states"),
        ):
            refused = r.refusal(lambda: self._require_alone(what))
            out[name] = (
                r.AnalysisRoute(r.REFUSED, refused)
                if refused
                else r.AnalysisRoute(
                    r.EXACT,
                    "A place at a time: the chances of which unit is "
                    "fitted, and of the stock left, carried from mission "
                    "to mission.",
                )
            )
        refused = r.refusal(
            lambda: self._require_alone("expected missions completed")
        )
        out["missions_completed"] = (
            r.AnalysisRoute(r.REFUSED, refused)
            if refused
            else r.AnalysisRoute(
                r.EXACT,
                "The sum of each mission's chance: a phased mission whose "
                "components' lives are each place's units at the mission's "
                "start (one of the ages it may have, or failed), carried a "
                "place at a time; the places independent.",
            )
        )
        # The lives' uncertainty: each draw's campaign worked out as its
        # own, so refused where that is.
        ranged, _ = _mission_uncertainty.route_notes(
            _mission_uncertainty.of_campaign(self)
        )
        for name, require in (
            ("completion", self._require_no_swaps),
            (
                "missions_completed",
                partial(self._require_alone, "expected missions completed"),
            ),
            ("failures", partial(self._require_alone, "expected failures")),
        ):
            refused = r.refusal(
                partial(require, instead=_mission_uncertainty.SIMULATE_DRAWS)
            )
            out[f"{name}_uncertainty"] = (
                r.AnalysisRoute(r.REFUSED, refused or out[name].reason)
                if refused or out[name].route == r.REFUSED
                else r.AnalysisRoute(
                    r.SIMULATED,
                    "The components' lives drawn from their uncertainty, "
                    f"and each draw's campaign's {name} worked out as its "
                    f"own ({out[name].route})." + ranged,
                )
            )
        return out

    def __repr__(self) -> str:
        return (
            f"Campaign({len(self.legs)} legs "
            f"({', '.join(repr(leg.name) for leg in self.legs)}), "
            f"{len(self.members)} members, {len(self.components)} "
            "components each)"
        )
