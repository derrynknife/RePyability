"""How each analysis of an RBD is computed, found without running it.

An analysis is computed in one of four ways:

- **exact**: closed forms, or the exact structure function over exact
  node values;
- **numerical**: deterministic numerical methods (a convolution or a
  renewal equation on a grid, quadrature, root-finding, differences, an
  optimiser), which give the same result every time, to a small, stated
  error;
- **simulated**: Monte Carlo, reproducible with a seed;
- **refused**: the method raises.

``analysis_routes()`` gives the route of each analysis of a diagram
(``NonRepairableRBD``, ``RepairableRBD``), of the other kinds of system, of
a single part and of a life that RePyability works out. It takes refusals
from the checks the methods themselves run, so the report and the methods
agree.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Iterable, Optional, Tuple

EXACT, NUMERICAL, SIMULATED, REFUSED = (
    "exact",
    "numerical",
    "simulated",
    "refused",
)
_RANK = {EXACT: 0, NUMERICAL: 1, SIMULATED: 2, REFUSED: 3}


@dataclass(frozen=True)
class AnalysisRoute:
    """How one analysis of a diagram, a part or a life is computed.

    Attributes
    ----------
    route : str
        ``"exact"``, ``"numerical"``, ``"simulated"`` or ``"refused"`` (see
        ``repyability.rbd.routes``).
    reason : str
        Why. For ``"refused"``, the message the method raises.
    nodes : tuple
        The nodes that decide the route, if any: those whose values are
        numerical or simulated, or that the method refuses.
    engine : str or None
        For a ``RepairableRBD`` simulation, the engine ``engine="auto"``
        runs a long simulation on: ``"numba"`` or ``"python"`` (see
        ``engine_reason``). None otherwise.
    engine_reason : str
        Why that engine.
    twin : str
        For a ``RepairableRBD``'s simulated availability and cost: the
        exact twin ``control_variate=True`` controls the estimate by (see
        [`ControlVariate`][repyability.ControlVariate]), as what it leaves
        out of the system, or why there is none. "" otherwise.
    may_refuse : str
        For a route that is not ``"refused"`` but whose call can still
        refuse, depending on what is asked (the times, ``rtol``): when it
        does, and what to use instead. "" where the call always gives its
        values.
    solver : str
        Where an analysis works its values out in one of several ways,
        the short name of the one it takes for this diagram, to tell them
        apart by (``reason`` says it in words). For the
        ``first_failure_sf`` and ``mean_time_to_first_failure`` of a
        ``RepairableRBD``: ``"series"`` (a product of the components'
        survival functions), ``"chain"`` (the Markov chain of exponential
        components), ``"phases"`` (the chain with the other lives and
        repairs followed over time) or ``"dates"`` (the chain followed from
        one test, or planned replacement, to the next). "" where there is
        one way.
    """

    route: str
    reason: str
    nodes: Tuple[Hashable, ...] = ()
    engine: Optional[str] = None
    engine_reason: str = ""
    twin: str = ""
    may_refuse: str = ""
    solver: str = ""

    def to_dict(self) -> dict:
        """The route as plain data, ready for ``json.dumps``: its
        fields by name, the nodes as a list.

        Returns
        -------
        dict
            ``route``, ``reason``, ``nodes``, ``engine``,
            ``engine_reason``, ``twin``, ``may_refuse`` and ``solver``.
        """
        from repyability.rbd.results import plain

        return {
            name: plain(getattr(self, name))
            for name in self.__dataclass_fields__
        }

    def __str__(self) -> str:
        text = f"{self.route}: {self.reason}"
        if self.engine is not None:
            text += f" Engine: {self.engine} ({self.engine_reason})."
        if self.twin:
            text += f" Exact twin: {self.twin}"
        if self.may_refuse:
            text += f" May refuse: {self.may_refuse}"
        return text


class AnalysisRoutes(dict):
    """The routes of an object's analyses, as ``analysis_routes()`` gives
    them: a dict of [`AnalysisRoute`][repyability.AnalysisRoute] by method
    name, which prints one method a line, ``name: route -- reason`` (the
    reason's first sentence).

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import NonRepairableRBD
    >>> rbd = NonRepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {"c": surv.Exponential.from_params([0.01])},
    ... )
    >>> routes = rbd.analysis_routes()
    >>> routes["mean"].route
    'numerical'
    >>> print(routes)  # doctest: +ELLIPSIS
    Hf: exact -- The structure function over the node reliabilities, exactly.
    agree_allocation: exact -- ...
    ...
    unreliability_interval: simulated -- ...
    """

    def to_dict(self) -> dict:
        """The routes as plain data, ready for ``json.dumps``: each
        route's ``to_dict()`` by method name.

        Returns
        -------
        dict
            ``{method: route.to_dict()}``.
        """
        return {name: route.to_dict() for name, route in self.items()}

    def __str__(self) -> str:
        return "\n".join(
            f"{name}: {route.route}"
            f"{' (may refuse)' if route.may_refuse else ''} -- "
            f"{_first_sentence(route.reason)}"
            for name, route in self.items()
        )

    __repr__ = __str__


def _first_sentence(reason: str) -> str:
    """``reason`` on one line: its first sentence, when it has more."""
    text = " ".join(reason.split())
    cut = text.find(". ")
    return text if cut < 0 else text[: cut + 1]


class Refused(ValueError):
    """An analysis refused because what it is asked of has nothing it works
    on (no capacities, no component under age replacement, nothing priced,
    ...).
    A ``ValueError``, as these always were; refusals of what an analysis
    cannot work out are ``NotImplementedError``."""


def refusal(check: Callable[[], object]) -> Optional[str]:
    """The message of the refusal (``NotImplementedError`` or ``Refused``)
    that ``check`` raises, or None if it passes. Any other error is a
    fault, and is raised."""
    try:
        check()
    except (NotImplementedError, Refused) as error:
        return str(error)
    return None


def checked(
    route: str,
    reason: str,
    *checks: Callable[[], object],
    may_refuse: str = "",
) -> AnalysisRoute:
    """An analysis worked out by ``route``, or refused as the first of its
    ``checks`` that refuses does."""
    for check in checks:
        message = refusal(check)
        if message:
            return refused(message)
    return AnalysisRoute(route, reason, may_refuse=may_refuse)


#: The route of the allocations that share a series system's target out by
#: numbers given for each node.
SHARED_OUT = AnalysisRoute(
    EXACT, "A closed form in the numbers given (not the node models)."
)

#: How a Bayesian fit's posterior predictive's reliability is worked out.
PREDICTIVE_HOW = (
    "its Bayesian fit's posterior predictive: the survival at each "
    "posterior point, averaged"
)

#: How a joint node's reliability is worked out.
JOINT_HOW = (
    "its joint model's prediction, by quadrature over the unit's marker "
    "path"
)


def model_route(model) -> Tuple[str, str]:
    """How a node model's reliability (its ``sf``) is obtained: the route,
    and a phrase saying how."""
    from surpyval import Parametric

    from ._bayesian_life import PosteriorPredictive
    from ._covariate_schedule import ClockLife
    from .helper_classes import PerfectReliability, PerfectUnreliability
    from .joint_node import JointNode
    from .load_sharing_node import LoadSharingModel
    from .markov_node import MarkovComponent
    from .non_repairable_rbd import NonRepairableRBD
    from .regression_node import RegressionNode
    from .repeated_node import RepeatedNode
    from .repeated_standby_node import RepeatedStandbyNode
    from .standby_node import StandbyModel

    if model is PerfectReliability or model is PerfectUnreliability:
        return EXACT, "a constant"
    if isinstance(model, ClockLife):
        return REFUSED, str(model._no_reliability())
    if isinstance(model, (StandbyModel, LoadSharingModel)):
        if model.is_simulated:
            return REFUSED, str(model._no_reliability())
        how = getattr(model._sf_model, "how", None)
        if how is None:
            return EXACT, "a closed form"
        route = getattr(model._sf_model, "route", NUMERICAL)
        return _of_units(route, how, _units(model))
    if isinstance(model, RepeatedStandbyNode):
        return _of_units(NUMERICAL, model._sf_model.how, _units(model))
    if isinstance(model, RepeatedNode):
        return model_route(model.model)
    if isinstance(model, NonRepairableRBD):
        if model.structure_check["is_too_meshed"]:
            return REFUSED, str(model._too_meshed())
        many = model._too_many_outcomes()
        if many is not None:
            return REFUSED, many
        inner = {n: model_route(m) for n, m in model.reliabilities.items()}
        refusals = [how for route, how in inner.values() if route == REFUSED]
        if refusals:
            return REFUSED, refusals[0]
        worst = max(
            (route for route, _ in inner.values()), key=_RANK.__getitem__
        )
        if worst == EXACT:
            return EXACT, "a nested RBD of exact nodes"
        which = [n for n, (route, _) in inner.items() if route == worst]
        return worst, f"a nested RBD with {worst} nodes {_names(which)}"
    if isinstance(model, Parametric):
        return EXACT, "a closed form"
    if isinstance(model, JointNode):
        return NUMERICAL, JOINT_HOW
    if isinstance(model, PosteriorPredictive):
        return EXACT, PREDICTIVE_HOW
    if isinstance(model, MarkovComponent):
        return EXACT, "the Markov chain of its states"
    if isinstance(model, RegressionNode):
        if model.schedule is None or hasattr(model.schedule, "edges"):
            return EXACT, "its regression model at its covariates"
        return NUMERICAL, "its hazard integrated along its covariates' path"
    return EXACT, "its own sf"


def _units(model) -> list:
    """The lives a node model is made of (none for a life of its own)."""
    from .load_sharing_node import LoadSharingModel
    from .non_repairable_rbd import NonRepairableRBD
    from .repeated_node import RepeatedNode
    from .repeated_standby_node import RepeatedStandbyNode
    from .standby_node import StandbyModel

    if isinstance(model, StandbyModel):
        return list(model.reliabilities)
    if isinstance(model, NonRepairableRBD):
        return list(model.reliabilities.values())
    if isinstance(model, LoadSharingModel):
        return list(model._baselines)
    if isinstance(model, (RepeatedNode, RepeatedStandbyNode)):
        return [model.model]
    return []


def _of_units(
    route: str, how: str, units, unit_route=model_route
) -> Tuple[str, str]:
    """How a life made of ``units``' lives by a method of ``route`` is
    obtained: as they are where one of them has no such value
    (``unit_route``) or is worked out less exactly."""
    of_units = [unit_route(unit) for unit in units]
    for refusing in of_units:
        if refusing[0] == REFUSED:
            return refusing
    worst = max(of_units, key=lambda unit: _RANK[unit[0]], default=(EXACT, ""))
    if _RANK[worst[0]] > _RANK[route]:
        return worst[0], f"{how}, some of them {worst[0]} ({worst[1]})"
    return route, how


def mean_route(model) -> Tuple[str, str]:
    """How a node model's mean lifetime (its ``mean()``) is found: the route,
    and a phrase saying how, or the message its ``mean()`` would raise."""
    from ._bayesian_life import PosteriorPredictive
    from ._covariate_schedule import ClockLife
    from .degrading_node import DegradingNode
    from .joint_node import JointNode
    from .load_sharing_node import LoadSharingModel
    from .non_repairable_rbd import NonRepairableRBD
    from .regression_node import RegressionNode
    from .repeated_node import RepeatedNode
    from .repeated_standby_node import RepeatedStandbyNode
    from .standby_node import StandbyModel

    if isinstance(model, ClockLife):
        return REFUSED, str(model._no_reliability("mean life"))
    if isinstance(model, NonRepairableRBD):
        message = refusal(model._require_lifetimes)
        if message:
            return REFUSED, message
    if isinstance(model, (NonRepairableRBD, RepeatedNode)):
        route, how = model_route(model)
        if route == REFUSED:
            return route, how
        if route == EXACT:
            return NUMERICAL, "the area under its exact reliability"
        return route, f"the area under its reliability, from {how}"
    if isinstance(model, DegradingNode):
        return _of_units(
            EXACT,
            "the sum of its stages' mean times",
            _units(model),
            mean_route,
        )
    if isinstance(model, (StandbyModel, LoadSharingModel)):
        if model.is_simulated:
            return REFUSED, str(model._no_reliability("mean life"))
        route, how = model_route(model)
        if route == EXACT and getattr(model._sf_model, "how", None):
            return NUMERICAL, f"the area under its exact reliability ({how})"
        return route, how
    if isinstance(model, RepeatedStandbyNode):
        return model_route(model)
    if isinstance(model, RegressionNode):
        improper = refusal(model._require_proper)
        if improper:
            return REFUSED, improper
        return NUMERICAL, "the area under its survival function"
    if isinstance(model, JointNode):
        return NUMERICAL, "the area under its prediction's survival"
    if isinstance(model, PosteriorPredictive):
        return EXACT, "its posterior points' means, averaged"
    return EXACT, "its model's mean"


def _may_jump(model) -> bool:
    """Whether a node model, or a life it is made of, has a chance of
    ending at one given instant after 0."""
    from ._dependent_lifetimes import jumps
    from ._mean_lifetime import model_breaks

    units = _units(model)
    if units:
        return any(_may_jump(unit) for unit in units)
    return jumps(model, model_breaks(model))


def life_density_route(model) -> AnalysisRoute:
    """How a node model's density (its ``df``) is obtained: as its
    reliability is, and it may be refused where a life it is made of has a
    chance of ending at one given instant after 0."""
    route, how = model_route(model)
    if route == REFUSED:
        return refused(how)
    return AnalysisRoute(
        route,
        f"From what gives its reliability, not a difference of it: {how}.",
        may_refuse=(
            "where it may fail at one given instant (a life it is made of "
            "is always of the same length, say), as it has no density "
            "there: ask for ff instead."
            if _may_jump(model)
            else ""
        ),
    )


def with_nodes(
    route: str,
    reason: str,
    nodes: Dict[Hashable, Tuple[str, str]],
    effect: str = "values",
) -> AnalysisRoute:
    """An analysis computed from the nodes' ``effect`` (their reliabilities,
    say) by a method of ``route``: numerical or simulated too when some
    nodes' values are, naming them, and refused, as the first such node
    refuses, when some nodes have none."""
    refusing = {n: how for n, (r, how) in nodes.items() if r == REFUSED}
    if refusing:
        return AnalysisRoute(
            REFUSED, next(iter(refusing.values())), tuple(refusing)
        )
    for worse in (SIMULATED, NUMERICAL):
        which = {n: how for n, (r, how) in nodes.items() if r == worse}
        if which and _RANK[worse] > _RANK[route]:
            detail = "; ".join(f"{n!r}: {how}" for n, how in which.items())
            return AnalysisRoute(
                worse,
                f"{reason} Some nodes' {effect} are {worse} ({detail}).",
                tuple(which),
            )
    return AnalysisRoute(route, reason)


def density_route(
    element: str, models: Dict[Hashable, Any], grouped: bool = False
) -> Tuple[str, str]:
    """How a system's failure density is worked out from those of its
    elements (each an ``element``, with the ``models``), as
    ``_measures.rate_parts`` does, and why: exactly, but for an element whose
    own is by differences."""
    from repyability.rbd._measures import differenced

    by_differences = differenced(models)
    reason = (
        f"Each {element}'s Birnbaum importance times its failure density, "
        "its model's own"
    )
    if by_differences:
        reason += (
            " (differences of the probability of failing for "
            f"{by_differences})"
        )
    if grouped:
        reason += ", a common-cause group's part through each of its causes"
    return NUMERICAL if by_differences else EXACT, reason + ", added up."


def refused(message: str, nodes=()) -> AnalysisRoute:
    return AnalysisRoute(REFUSED, message, tuple(nodes))


def refused_but(
    out: dict, message: str, free: Iterable[str], drawn: Iterable[str] = ()
) -> None:
    """Refuse, in the route report ``out``, every exact or numerical analysis
    but those in ``free``, and the simulated ones in ``drawn``, which work
    the system out for each draw."""
    free, drawn = set(free), set(drawn)
    for name, route in out.items():
        if (route.route in (EXACT, NUMERICAL) and name not in free) or (
            route.route == SIMULATED and name in drawn
        ):
            out[name] = refused(message)


def _names(nodes) -> str:
    return ", ".join(repr(n) for n in nodes)
