"""Reliability block diagrams of non-repairable components.

Defines ``NonRepairableRBD``, which computes the reliability of a system of
non-repairable components from its block diagram, and the small helpers it
uses (``check_x`` and the ``NodeFailure`` simulation event).
"""

import functools
import inspect
import math
import pickle
from copy import copy
from dataclasses import dataclass, field
from queue import PriorityQueue
from types import SimpleNamespace
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
from numpy.typing import ArrayLike

from repyability.utils.checks import (
    is_number,
    no_distribution,
    one_of,
    real_array,
    simulation_options,
    structure_method,
)
from repyability.utils.wrappers import conditional_survival, numpy_seed

from . import _barlow_proschan, _ccf_modules
from . import _montecarlo as montecarlo
from . import _paired, _sensitivity
from . import capacity as _capacity
from . import redundancy_allocation
from ._bayesian_life import PosteriorPredictive, as_life
from ._degradation import check_life, is_degradation
from ._from_now import FromNow, LifeLeft
from ._importances import with_importances
from ._measures import (
    SystemValues,
    cumulative_hazard,
    density,
    density_by_differences,
    difference_steps,
    model_scale,
    rate_parts,
)
from ._model_utils import (
    MODEL_ERRORS,
    always_works,
    hazard_ratio,
    is_fixed_probability,
    is_mixture,
    lever_spec,
    lfp_p,
    model_ff,
    model_mean,
    parametric_spec,
    refuse_nonparametric,
)
from ._overrides import unit_life
from ._sampling import RowSampler, column, inverse_sampler, row_sampler
from .ccf import (
    VALIDITY,
    BetaFactor,
    CCFGroup,
    Shocks,
    as_groups,
    checked_groups,
)
from .ccf import parameters as ccf_parameters
from .ccf import shock_outcomes, validity_warning
from .ccf import with_parameters as with_ccf_parameters
from .degrading_node import DegradingNode
from .helper_classes import (
    PerfectReliability,
    PerfectUnreliability,
    perfect_class,
)
from .joint_node import JointNode, as_node, is_joint
from .load_sharing_node import LoadSharingModel
from .markov_node import MarkovComponent
from .modular import GraphStructure
from .node_state import NodeState
from .rbd import (
    RBD,
    Pairs,
    _check_on_infeasible_rbd,
    _node_collection,
    leaves_out_junctions,
)
from .redundancy_allocation import ComponentOption, active_unreliability
from .repeated_node import RepeatedNode
from .repeated_standby_node import RepeatedStandbyNode
from .results import (
    CapacityDistribution,
    ConfidenceInterval,
    ImportanceTable,
    Lever,
    RateBreakdown,
    RedundancyAllocation,
    ReliabilityRedundancyAllocation,
    TornadoResult,
    UncertaintyImportance,
    UncertaintyResult,
)
from .routes import EXACT, NUMERICAL, AnalysisRoute, Refused, model_route
from .shocks import written_shocks
from .standby_node import StandbyModel
from .uncertainty import (
    GIVEN,
    band,
    carried,
    check_draws,
    checked_sources,
    draw_ccf_models,
    draw_models,
    draw_with,
    fitted_together,
    gathered,
    input_band,
    input_label,
    model_values,
    moved_model,
    varied_ccf_parameters,
    varied_parameters,
    warn_half_named,
)

# Event class for simulation
#: Lifetimes per block of a parallel draw (see ``NonRepairableRBD.random``):
#: each block is seeded by its position, so a parallel draw does not depend
#: on the number of processes.
RANDOM_BLOCK = 10_000
#: About how many uniforms a vectorised draw works on at once: a large draw
#: takes its uniforms in rows of this many, from the same stream, so its
#: lifetimes are the same as in one piece, but its arrays stay in cache.
DRAW_UNIFORMS = 2**20


#: What a worker process of a parallel draw holds (see
#: ``_start_worker``).
_WORKER: Dict[str, Any] = {}


def _start_worker(saved: bytes) -> None:
    """Start a worker process of a parallel draw: unpickle the system, once
    for every block the worker draws (see ``montecarlo.dumps``)."""
    _WORKER["rbd"] = pickle.loads(saved)


def _random_block(task) -> np.ndarray:
    """One block of a parallel draw: of ``rbd``, or in a worker process
    (``rbd`` None) of the system it was started with."""
    rbd, size, seed, antithetic = task
    if rbd is None:
        rbd = _WORKER["rbd"]
    with numpy_seed(seed):
        return rbd._draw(size, antithetic)


def _row_blocks(size: int, width: int):
    """``(first row, rows)`` blocks of ``size`` rows of ``width`` uniforms,
    about ``DRAW_UNIFORMS`` a block."""
    rows = max(1, DRAW_UNIFORMS // max(width, 1))
    for first in range(0, size, rows):
        yield first, min(rows, size - first)


def _check_lifetimes(lifetimes: np.ndarray) -> None:
    if np.isnan(lifetimes).any():
        raise ValueError(
            "A node drew a NaN lifetime, which antithetic and common random "
            "number draws cannot order; draw without them."
        )


@dataclass(order=True)
class NodeFailure:
    """A node failure scheduled in the event-driven lifetime simulation.

    Instances compare by ``time`` only (``node`` is excluded from
    comparisons), so a ``queue.PriorityQueue`` of them yields the failures
    in time order. Used by the one-sample-at-a-time path of
    [`NonRepairableRBD.random`][repyability.NonRepairableRBD.random].

    Parameters
    ----------
    time : float
        The time at which the node fails.
    node : Hashable
        The name of the node that fails.
    """

    time: float
    node: Hashable = field(compare=False)


def check_x(func):
    """Decorate an RBD method so it accepts any time input ``x``.

    The wrapper normalises ``x`` and shapes the result to match it. The
    wrapped method always receives ``x`` as a float numpy array of at least
    one dimension. The caller-facing contract is numpy-style: a scalar ``x``
    returns a float (or a dict of floats, for the per-node and importance
    methods), and an array ``x`` returns the method's array (or dict of
    arrays) unchanged.

    ``x=None`` is allowed only for a fixed-probability RBD, where time is
    irrelevant and ``x = 1.0`` is used; for a time-varying RBD the wrapper
    raises a ValueError rather than failing cryptically downstream.

    Parameters
    ----------
    func : callable
        A method with signature ``func(self, x, *args, **kwargs)`` whose
        ``self`` has an ``is_fixed`` attribute.

    Returns
    -------
    callable
        The wrapped method, with signature
        ``wrap(self, x=None, *args, **kwargs)``.
    """

    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrap(obj, *args, **kwargs):
        # Bound first, so that a misspelt keyword is the TypeError Python
        # raises for it, not a complaint that ``x`` is missing.
        bound = signature.bind(obj, *args, **kwargs)
        bound.apply_defaults()
        x, scalar_in = _times(obj, bound.arguments["x"])
        bound.arguments["x"] = x
        result = func(*bound.args, **bound.kwargs)
        if scalar_in:
            if isinstance(result, dict):
                return {k: np.asarray(v).item() for k, v in result.items()}
            return np.asarray(result).item()
        return result

    return wrap


def _times(obj, x) -> tuple:
    """The time argument of an RBD method as a float array of at least one
    dimension, and whether it was a scalar. ``x=None`` stands for any time
    (1.0) in a fixed-probability RBD, and is refused in a time-varying
    one (``obj._KIND`` names the kind of diagram in the message)."""
    if x is None:
        if obj.is_fixed:
            x = 1.0
        else:
            raise ValueError(
                f"x is required: this {obj._KIND} is time-varying (at least "
                "one model's probability depends on time)."
            )
    scalar_in = np.ndim(x) == 0
    return np.atleast_1d(real_array(x, "x")), scalar_in


def _dsf_dparam(spec, j, x_arr, rel_step) -> np.ndarray:
    """Partial derivative of a model's ``sf`` at ``x_arr`` with respect to
    its ``j``-th parameter (``spec``, a ``parametric_spec``), by finite
    difference.

    ``spec.build`` rebuilds the model with a perturbed parameter (its
    offset kept as it is), so this works for any surpyval parametric
    distribution without hard-coding per-distribution derivative formulae.
    A central difference is used where both perturbations are valid; if one
    perturbation falls outside a parameter's admissible range (e.g. a
    probability leaving ``[0, 1]``) it falls back to a one-sided difference
    about the unperturbed value.
    """
    theta = spec.params[j]
    h = rel_step * abs(theta) if theta != 0.0 else rel_step

    def perturbed(delta):
        trial = list(spec.params)
        trial[j] = theta + delta
        try:
            return np.asarray(spec.build(trial).sf(x_arr), dtype=float)
        except MODEL_ERRORS:
            return None

    up = perturbed(h)
    down = perturbed(-h)
    if up is not None and down is not None:
        return (up - down) / (2.0 * h)
    # A perturbation hit a parameter bound; fall back to a one-sided
    # difference about the unperturbed value.
    base = np.asarray(spec.build(spec.params).sf(x_arr), dtype=float)
    if up is not None:
        return (up - base) / h
    if down is not None:
        return (base - down) / h
    return np.full(x_arr.shape, np.nan)


def _system_difference(at, theta, rel_step, base) -> np.ndarray:
    """The derivative of the system reliability in a parameter at
    ``theta``, by a central difference: ``at(value)`` gives the system's
    probabilities of working and of failing with the parameter at
    ``value`` (None where that is not a valid value), and ``base`` at
    ``theta``. The difference is of the probability of failing where it is
    the smaller (it keeps its precision), negated, else of working; it is
    one-sided where one side is not valid, and nan where neither is."""
    h = rel_step * abs(theta) if theta != 0.0 else rel_step
    up, down = at(theta + h), at(theta - h)
    works, fails = base
    if up is not None and down is not None:
        d_works = (up[0] - down[0]) / (2.0 * h)
        d_fails = (up[1] - down[1]) / (2.0 * h)
    elif up is not None:
        d_works, d_fails = (up[0] - works) / h, (up[1] - fails) / h
    elif down is not None:
        d_works, d_fails = (works - down[0]) / h, (fails - down[1]) / h
    else:
        return np.full(np.shape(works), np.nan)
    return np.where(fails <= works, -d_fails, d_works)


def ccf_group_sensitivity(
    system, group, spec, x: np.ndarray, rel_step: float
) -> Dict[str, np.ndarray]:
    """The sensitivities of a system's reliability at ``x`` to a
    common-cause group's parameters (see
    ``NonRepairableRBD.parameter_sensitivity``): its members' model's
    (``spec``, their one model's ``lever_spec``; None for none), each
    moved for every member at once, and its common-cause model's, named
    ``ccf_beta``, ``ccf_gamma``, ..., each by a central difference of the
    system's probabilities with the groups (see ``_system_difference``).
    ``system(members=None, model=None)`` gives the probabilities that the
    system works and that it fails, with the members' probabilities of
    working and of failing at ``members``, or the group's model replaced by
    ``model``."""
    base = system()
    out: Dict[str, np.ndarray] = {}
    if spec is not None:
        for j, name in enumerate(spec.names):

            def at_param(value, j=j):
                trial = list(spec.params)
                trial[j] = value
                try:
                    model = spec.build(trial)
                    works = np.asarray(model.sf(x), dtype=float)
                    fails = np.asarray(model.ff(x), dtype=float)
                except MODEL_ERRORS:
                    return None
                return system(members=(works, fails))

            out[name] = _system_difference(
                at_param, spec.params[j], rel_step, base
            )
    for name, value in ccf_parameters(group.model).items():

        def at_letter(value, name=name):
            try:
                model = with_ccf_parameters(group.model, {name: value})
            except ValueError:
                return None
            return system(model=model)

        out[f"ccf_{name}"] = _system_difference(
            at_letter, value, rel_step, base
        )
    return out


def _check_joint_state(node, model, state: NodeState) -> None:
    """Refuse a state that gives a joint node an age other than its
    prediction's: its reliability is from that age already, and a state's
    age would condition it again."""
    if not isinstance(model, JointNode) or not state.alive:
        return
    if not math.isclose(state.age, model.age, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(
            f"Node {node!r} is a joint model's unit, at age {model.age:g} "
            f"now (its prediction's age), and its reliability is from "
            f"then: a state of age {state.age:g} would condition it again. "
            "Leave it out of the state (or give it its prediction's age, "
            "or alive=False); for the unit at another age, predict again "
            "with given= that age and its readings since."
        )


def _stateable(model) -> bool:
    """True if a single scalar age applies unambiguously to ``model``.

    Excludes the composite / dynamic node models -- a standby arrangement,
    a repeated node, and a nested RBD -- whose conditioning semantics are
    out of scope for condition-based evaluation in this release.
    """
    return not isinstance(
        model,
        (
            StandbyModel,
            RepeatedStandbyNode,
            LoadSharingModel,
            RepeatedNode,
            RBD,
        ),
    )


def _check_model(node, model) -> None:
    """Raise if a node's model is not one (it has no ``sf``, or it is a
    surpyval distribution itself, whose ``sf`` needs parameters, #233),
    saying what to give instead; a number most likely means a
    probability."""
    no_distribution(model, f"The model of node {node!r}")
    if isinstance(model, MarkovComponent) and model.repairable:
        raise ValueError(
            f"The model of node {node!r} is a Markov component that is "
            "restored from its failed states, so it has no one lifetime: "
            "give it as a component of a RepairableRBD, or leave out the "
            "transitions back for the time to its first failure."
        )
    if is_joint(model) and not isinstance(model, JointNode):
        raise TypeError(
            f"The model of node {node!r} is a surpyval JointModel, whose "
            "survival is of a unit given its covariates, readings and age: "
            "give the unit's prediction (joint_model.predict(Z, markers, "
            "given)), or JointNode(joint_model, Z=..., markers=..., "
            "age=...)."
        )
    if is_degradation(model):
        check_life(model, f"The model of node {node!r}")
    if callable(getattr(model, "sf", None)):
        return
    if isinstance(model, (int, float)) and not isinstance(model, bool):
        value = float(model)
        hint = ""
        if 0.0 <= value <= 1.0:
            hint = (
                f" (if {value:g} is its reliability, "
                f"FixedEventProbability.from_params({1.0 - value:g}))"
            )
        raise TypeError(
            f"The model of node {node!r} is the number {model!r}, not a "
            "model with a survival function (sf). For a node that fails "
            "with a fixed probability q, give "
            f"surpyval.FixedEventProbability.from_params(q), q being its "
            f"probability of failing{hint}; for one with a lifetime, a "
            "surpyval distribution such as "
            "surpyval.Weibull.from_params([alpha, beta])."
        )
    raise TypeError(
        f"The model of node {node!r} is {model!r}, which has no survival "
        "function (sf): give a surpyval model (e.g. "
        "surpyval.Weibull.from_params([alpha, beta]), or "
        "surpyval.FixedEventProbability.from_params(q) for a fixed "
        "probability of failing), a node class of RePyability's, or another "
        "NonRepairableRBD."
    )


class NonRepairableRBD(RBD):
    """A reliability block diagram (RBD) of non-repairable components.

    The diagram is a directed acyclic graph with exactly one input node (no
    predecessors) and one output node (no successors). Every other node is
    a component with a reliability model, and the system works while a
    path of working components joins the input to the output (``k`` makes
    a node k-out-of-n). Components fail independently, except within the
    common-cause groups given in ``ccf_groups``.

    The system reliability [`sf`][repyability.NonRepairableRBD.sf] is
    computed exactly from the node reliabilities, by a decomposition of
    the structure into modules (see the guide's concepts); the other
    analytic methods build on it. The mean
    time to failure [`mean`][repyability.NonRepairableRBD.mean] integrates
    it (``method="simulate"`` estimates it from simulated lifetimes
    instead), and [`random`][repyability.NonRepairableRBD.random] draws
    lifetimes for the simulations. ``analysis_routes()`` says how each
    analysis is computed.

    A node model can be:

    - a surpyval distribution: parametric (e.g.
      ``surpyval.Weibull.from_params([100, 2])`` or a fitted model), a
      ``MixtureModel``, a fitted Wiener or gamma degradation process (its
      time to the threshold), or a fixed per-demand probability
      (``surpyval.FixedEventProbability``);
      not a non-parametric fit (e.g. a ``surpyval.KaplanMeier`` fit),
      which is refused: fit a parametric distribution in surpyval;
    - a composite node: a [`StandbyModel`][repyability.StandbyModel],
      [`LoadSharingModel`][repyability.LoadSharingModel],
      [`RepeatedNode`][repyability.RepeatedNode],
      [`RepeatedStandbyNode`][repyability.RepeatedStandbyNode],
      [`RegressionNode`][repyability.RegressionNode] or another
      ``NonRepairableRBD`` nested as a single node;
    - one unit of a fitted surpyval joint model (readings and failures),
      given its readings: its ``DynamicPrediction`` (``predict``), or a
      [`JointNode`][repyability.JointNode], whose reliability is from now;
    - [`PerfectReliability`][repyability.PerfectReliability] or
      [`PerfectUnreliability`][repyability.PerfectUnreliability].

    If every node is a fixed probability the RBD is fixed-probability (see
    [`is_fixed`][repyability.NonRepairableRBD.is_fixed]) and the time
    argument of its methods may be omitted.

    Parameters
    ----------
    edges : Iterable[tuple[Hashable, Hashable]]
        The directed edges ``(from_node, to_node)`` of the diagram, e.g.
        ``[("in", "a"), ("a", "out")]``.
    reliabilities : dict
        ``{node: model}`` for every component node (see above). A value
        that is the name of another node in this dict makes the key a
        *repeated* node: the same physical component drawn a second time.
        It stays where it is drawn, and every appearance is the one
        component: it works, or has failed, in all of them at once. That
        node cannot itself be a repeat. The input and output nodes need no
        entry: they are always perfectly reliable. A model given for one
        (other than ``PerfectReliability``) is refused as an invalid
        structure, since it would be ignored: most likely a component's
        edge to the output node, or from the input node, is missing.
    k : dict[Any, int], optional
        ``{node: k}`` for k-out-of-n nodes: a node with ``n`` predecessors
        is reached only when at least ``k`` of them are reached through
        working components (and it must work itself). By default ``k`` is
        1 for every node. For example, three parallel units feeding the
        output node ``"out"`` with ``k={"out": 2}`` form a 2-out-of-3
        system.
    input_node : Hashable, optional
        The input node. By default it is inferred as the unique node with
        no predecessors; naming it does not relax that requirement. A name
        not in the diagram, or a node with predecessors, raises a
        ValueError.
    output_node : Hashable, optional
        The output node. By default it is inferred as the unique node with
        no successors; naming it does not relax that requirement. A name
        not in the diagram, or a node with successors, raises a
        ValueError.
    on_infeasible_rbd : str, optional
        What to do if the diagram is invalid: ``"raise"`` (the default)
        raises a ValueError, while ``"warn"`` and ``"ignore"`` carry on,
        after emitting a UserWarning that lists the problems or silently.
        The results of an invalid RBD are not meaningful. Invalid diagrams
        include a cycle, more than one input or output node, a node
        without a model, and a ``k`` that is zero, exceeds the node's
        number of incoming branches or names an unknown node. The findings
        are kept in ``structure_check``.
    ccf_groups : Iterable[CCFGroup], optional
        Common-cause failure groups ([`CCFGroup`][repyability.CCFGroup]),
        by default none. Each member must be a component node (not the
        input or output node, nor a repeated node) in at most one group,
        and a group's members must have identical models (compared by
        their serialised form; the check is skipped for models that cannot
        be serialised). The groups are honoured by ``sf``/``ff`` and the
        methods computed from them (``reliability``, ``unreliability``,
        ``df``, ``hf``, ``Hf``, ``cs``, ``time_to_reliability``,
        ``bx_life``), by the importance measures (a member conditioned on
        its state through the groups' shock outcomes), by
        ``parameter_sensitivity`` (a group's parameters reported together),
        by the parameter-uncertainty methods (a group's members drawn
        together, and its model too if asked) and by the redundancy
        allocations (a ``BetaFactor`` member's copies join its group). A
        group splitting the failure rate (``basis="rate"``) is also in
        ``mean``, the MTTF methods and ``random``; one splitting a
        probability (the default) ``mean`` refuses and ``random`` leaves
        out, and the RBD warns when its members' probability of failing
        passes 0.1. The condition-based methods raise
        NotImplementedError.
    capacity : dict[Any, float or dict], optional
        Each node's capacity, keyed by node name, by default None: the
        throughput it passes while it works, a positive number in any unit
        (the same for every node), or a dict ``{level: probability}`` of the
        levels it works at and the probability of each while it works; for
        [`capacity_distribution`][repyability.NonRepairableRBD.capacity_distribution].
        A failed node passes nothing. A node with no capacity given limits
        nothing (``inf``), unless its model has capacities of its own: a
        [`DegradingNode`][repyability.DegradingNode]'s stages, or a nested
        ``NonRepairableRBD`` with capacities, whose distribution it then
        has. A repeated node has the capacity of the node it repeats,
        wherever it is drawn: give that node's.


    Attributes
    ----------
    reliabilities : dict
        ``{node: model}`` as used: it includes the input and output nodes
        (as [`PerfectReliability`][repyability.PerfectReliability]) and
        leaves out the repeated nodes.
    repeated : dict
        ``{repeated_node: node_it_repeats}``.
    ccf_groups : list[CCFGroup]
        The validated common-cause groups.
    capacity : dict
        The capacities given, keyed by node name, as floats.
    nodes : list
        The component nodes: every node except the input and output nodes
        and the repeated nodes (each is the component it repeats).
    input_node : Hashable
        The input node.
    output_node : Hashable
        The output node.
    structure_check : dict
        The findings of the structural validation, e.g. ``"is_valid"``,
        ``"has_cycles"``, ``"nodes_with_no_reliability_distribution"``,
        ``"all_distributions_fixed"`` and ``"non_analytic_nodes"``.

    Raises
    ------
    ValueError
        If ``on_infeasible_rbd`` is not an allowed value, a node's model is
        its own name, ``input_node`` or ``output_node`` is not in the
        diagram, the diagram is invalid (with ``on_infeasible_rbd="raise"``),
        ``ccf_groups`` is invalid, or a capacity is not a positive number or
        is for a node that cannot take one (the input or output node, a
        repeated node, or one not in the diagram).

    Examples
    --------
    Two pumps in parallel, feeding a valve in series:

    >>> import surpyval as surv
    >>> from repyability import NonRepairableRBD
    >>> pump = surv.Weibull.from_params([1000, 1.5])
    >>> valve = surv.Exponential.from_params([1e-4])
    >>> rbd = NonRepairableRBD(
    ...     [("in", "p1"), ("in", "p2"), ("p1", "v"), ("p2", "v"),
    ...      ("v", "out")],
    ...     {"p1": pump, "p2": pump, "v": valve},
    ... )
    >>> rbd.input_node, rbd.output_node, rbd.nodes
    ('in', 'out', ['p1', 'p2', 'v'])
    >>> round(rbd.sf(100), 4)
    0.9891

    A 2-out-of-3 system of fixed-probability units, so ``x`` may be
    omitted:

    >>> from surpyval import FixedEventProbability
    >>> unit = FixedEventProbability.from_params(0.1)
    >>> edges = [("in", u) for u in "abc"] + [(u, "out") for u in "abc"]
    >>> two_of_three = NonRepairableRBD(
    ...     edges, {u: unit for u in "abc"}, k={"out": 2}
    ... )
    >>> round(two_of_three.sf(), 4)
    0.972

    A repeated node: one power supply drawn in both branches (``"psu2"``
    repeats ``"psu"``), so its failure fails both:

    >>> shared = NonRepairableRBD(
    ...     [("in", "a"), ("a", "psu"), ("psu", "out"),
    ...      ("in", "b"), ("b", "psu2"), ("psu2", "out")],
    ...     {"a": unit, "b": unit, "psu": unit, "psu2": "psu"},
    ... )
    >>> shared.repeated
    {'psu2': 'psu'}
    >>> round(shared.sf(), 4)
    0.891

    A beta-factor common cause coupling two parallel units lowers the
    independent result of 0.99:

    >>> from repyability import BetaFactor, CCFGroup
    >>> coupled = NonRepairableRBD(
    ...     [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")],
    ...     {"a": unit, "b": unit},
    ...     ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    ... )
    >>> round(coupled.sf(), 4)
    0.982
    """

    def __init__(
        self,
        edges: Iterable[tuple[Hashable, Hashable]],
        reliabilities: dict[Any, Any],
        k: Optional[dict[Any, int]] = None,
        input_node: Optional[Any] = None,
        output_node: Optional[Any] = None,
        on_infeasible_rbd: str = "raise",
        ccf_groups: Optional[Iterable[CCFGroup]] = None,
        capacity: Optional[dict[Any, float]] = None,
    ):
        _check_on_infeasible_rbd(on_infeasible_rbd)
        # Capture the constructor inputs verbatim (before any mutation) so the
        # RBD can be faithfully serialised via to_dict()/to_json().
        edges = list(edges)
        ccf_groups = as_groups(ccf_groups)
        # PerfectReliability() stands for the class (#232).
        # A joint model's prediction is the JointNode of its unit.
        reliabilities = {
            node: perfect_class(as_life(as_node(model)))
            for node, model in reliabilities.items()
        }
        self._init_args = {
            "edges": [tuple(e) for e in edges],
            "reliabilities": dict(reliabilities),
            "k": dict(k) if k else None,
            "input_node": input_node,
            "output_node": output_node,
            "on_infeasible_rbd": on_infeasible_rbd,
            "ccf_groups": ccf_groups,
            "capacity": dict(capacity) if capacity else None,
        }
        # Shocks at a rate of their own are written into the structure,
        # each cause an exponential component after every member it fails
        # (``shock_nodes``): from here on the diagram is the one written
        # out, as if given so, and it is saved as it was given
        # (``_given_args``).
        self.shock_groups = [
            g for g in ccf_groups if isinstance(g.model, Shocks)
        ]
        if self.shock_groups:
            self._given_args = dict(self._init_args)
            ccf_groups = [
                g for g in ccf_groups if not isinstance(g.model, Shocks)
            ]
            edges, reliabilities = written_shocks(
                edges, reliabilities, self.shock_groups
            )
            self._init_args = {
                **self._init_args,
                "edges": [tuple(e) for e in edges],
                "reliabilities": dict(reliabilities),
                "ccf_groups": ccf_groups,
            }
        reliabilities = copy(reliabilities)
        for key, value in reliabilities.items():
            if key == value:
                raise ValueError(
                    "Reliability dict cannot point to a node to itself"
                )
        # repeated checks if something was referenced from another node
        repeated = {
            k: v for k, v in reliabilities.items() if v in reliabilities.keys()
        }
        for node, target in repeated.items():
            if target not in repeated:
                continue
            # A repeat names the component it repeats, not another repeat.
            seen, root = [node, target], repeated[target]
            while root in repeated and root not in seen:
                seen.append(root)
                root = repeated[root]
            if root in repeated:
                raise ValueError(
                    f"Nodes {', '.join(repr(n) for n in seen)} repeat each "
                    "other, and none of them names a model: a repeated node "
                    "names the component (with a model) it repeats."
                )
            raise ValueError(
                f"Node {node!r} repeats {target!r}, which is itself a repeat "
                f"of {repeated[target]!r}: a repeated node names the "
                f"component it repeats, so point {node!r} at {root!r}."
            )

        reliabilities = {
            k: v
            for k, v in reliabilities.items()
            if v not in reliabilities.keys()
        }
        for node, model in reliabilities.items():
            _check_model(node, model)

        # A repeated node stays where it is drawn, and the exact engine
        # treats every appearance as the one component it repeats (joining
        # the nodes in the graph instead would add paths the diagram does
        # not have). Set before the base class works out the structure,
        # with the names given models, which it checks against the edges.
        self._aliases = dict(repeated)
        self._models_given = list(reliabilities) + list(repeated)
        # The junctions (see ``_junctions``), known before the base class
        # works out the structure: its irrelevant nodes are found with them
        # folded in.
        self._junctions_given = frozenset(
            name
            for name, model in reliabilities.items()
            if model is PerfectReliability
        )
        self._perfect_given = frozenset(
            name
            for name, model in reliabilities.items()
            if always_works(model)
        )
        super().__init__(
            edges,
            None,
            k,
            input_node,
            output_node,
            on_infeasible_rbd,
            capacity=capacity,
        )
        self.structure_check["has_repeated_node_in_cycle"] = False
        # A model for a name in no edge is not part of the diagram (the
        # structure check reports it).
        unused = set(self.structure_check["nodes_in_no_edge"])
        reliabilities = {
            n: m for n, m in reliabilities.items() if n not in unused
        }
        repeated = {n: m for n, m in repeated.items() if n not in unused}
        self._aliases = dict(repeated)

        # Check for repeated cycles or non-repeated cycles
        if self.structure_check["has_unique_input_node"]:
            reliabilities[self.input_node] = PerfectReliability
        if self.structure_check["has_unique_output_node"]:
            reliabilities[self.output_node] = PerfectReliability

        # The nodes in the edges with no model, as the base class found them.
        missing = list(self.structure_check["nodes_with_no_model"])
        self.structure_check["is_missing_distributions"] = bool(missing)
        self.structure_check["nodes_with_no_reliability_distribution"] = (
            missing
        )

        self.reliabilities = reliabilities
        refuse_nonparametric(reliabilities)
        self.repeated = repeated
        self.ccf_groups = self._validate_ccf_groups(ccf_groups)
        # The groups warned of splitting a probability beyond VALIDITY.
        self._ccf_warned: set = set()

        self._fixed_probs: bool = all(
            self._model_is_fixed(model)
            for model in self.reliabilities.values()
        )
        self.structure_check["all_distributions_fixed"] = self._fixed_probs

        # Record whether the system reliability can be solved analytically
        # (equivalently with the BDD), or whether it requires simulation
        # because one or more nodes are simulation-based (e.g. standby nodes).
        non_analytic_nodes = self.get_non_analytic_nodes()
        self.structure_check["is_analytically_solvable"] = (
            len(non_analytic_nodes) == 0
        )
        self.structure_check["non_analytic_nodes"] = non_analytic_nodes

    _SIMULATE_INSTEAD = (
        "random, mean(method='simulate'), mean_time_to_failure_interval and "
        "unreliability_interval simulate it."
    )

    def _repr_details(self) -> List[str]:
        """Repeated nodes, perfect junctions and common-cause groups, for
        ``repr``."""
        out = []
        repeated = getattr(self, "repeated", {})
        if repeated:
            out.append(f"{len(repeated)} repeated node(s)")
        junctions = self._junctions()
        if junctions:
            out.append(
                "junction(s) "
                + ", ".join(repr(n) for n in sorted(junctions, key=str))
            )
        groups = getattr(self, "ccf_groups", [])
        if groups:
            out.append(f"{len(groups)} common-cause group(s)")
        return out

    def _junctions(self) -> frozenset:
        """The ``PerfectReliability`` nodes: drawing devices, such as a
        k-out-of-n vote (see ``RBD._junctions``), among the nodes drawn
        (known as the base class works out the structure)."""
        return frozenset(
            node for node in self.nodes if node in self._junctions_given
        )

    def _validate_node_overrides(self, working_nodes, broken_nodes) -> None:
        """Extends the base check with the repeated-node rule: a repeated node
        has been collapsed into the node it repeats, so it cannot be
        independently forced working or broken (in either set)."""
        for label, nodes in (
            ("working_nodes", working_nodes),
            ("broken_nodes", broken_nodes),
        ):
            for node in _node_collection(label, nodes):
                if node in self.repeated:
                    raise ValueError(
                        f"Node {node}, given to {label}, is a repeat of node "
                        f"{self.repeated[node]}. Create a new RBD where it is "
                        "not a repeated node."
                    )
        super()._validate_node_overrides(working_nodes, broken_nodes)

    @check_x
    def sf(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> Union[float, np.ndarray]:
        """System reliability (survival function) at time/s ``x``.

        The probability that the system is still working at ``x``,
        computed exactly from each node's reliability ``sf(x)`` by a
        Shannon decomposition of the structure's modules. Nodes are
        independent apart from any
        common-cause groups: with ``ccf_groups`` each group is conditioned
        on within the smallest module holding its members, or its shared
        causes written out as events of their own where a module's groups
        would multiply their outcomes (see the common-cause guide),
        so the cost grows with the number of groups rather than doubling.

        ``working_nodes`` and ``broken_nodes`` condition on the state of
        some components by setting their reliability to 1 or 0, e.g. to
        see the system reliability once a component has failed.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD (see
            [`is_fixed`][repyability.NonRepairableRBD.is_fixed]). A time
            before 0 gives the reliability at 0 (1 for lifetimes), as the
            nodes' lifetime distributions do; a ``RepairableRBD``, whose
            history starts at 0, refuses one.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.
        method : str, optional
            ``"p"`` or ``"paths"`` (the default) works out the probability
            that the system works; ``"c"`` or ``"cuts"`` the probability
            that it fails, and returns its complement. Both use the same
            decomposition, are exact and give the same result.

        Returns
        -------
        float or numpy.ndarray
            The system reliability: a float for scalar ``x``, an array for
            array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD, or a working/broken
            node is unknown, is the input or output node, is in both sets,
            or is a repeat of another node.
        NotImplementedError
            If a working/broken node is a member of a common-cause group.

        Examples
        --------
        Two components in parallel, each 90% reliable, so the system is
        ``1 - 0.1 * 0.1 = 0.99`` reliable:

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {
        ...         "a": FixedEventProbability.from_params(0.1),
        ...         "b": FixedEventProbability.from_params(0.1),
        ...     },
        ... )
        >>> round(rbd.sf(), 4)
        0.99

        Conditioning on node ``"a"`` having failed leaves only ``"b"``:

        >>> round(rbd.sf(broken_nodes=["a"]), 4)
        0.9
        """
        # Normalise the (optional) node overrides into sets for O(1) lookup.
        working_nodes, broken_nodes = self._held_nodes(
            working_nodes, broken_nodes
        )

        node_probabilities = self._base_node_probabilities(
            x, working_nodes, broken_nodes
        )
        if self.ccf_groups:
            return self._ccf_system_probability(
                node_probabilities, working_nodes, broken_nodes, method
            )
        return self.system_probability(node_probabilities, method=method)

    def _base_node_probabilities(
        self, x, working_nodes, broken_nodes
    ) -> Dict[Any, np.ndarray]:
        """Per-node reliability at ``x``, honouring the working/broken
        overrides (perfectly reliable / perfectly unreliable)."""
        node_probabilities: dict[Any, np.ndarray] = {}
        for node_name in self.reliabilities.keys():
            if node_name in working_nodes:
                node_probabilities[node_name] = PerfectReliability.sf(x)
            elif node_name in broken_nodes:
                node_probabilities[node_name] = PerfectUnreliability.sf(x)
            else:
                node_probabilities[node_name] = self.reliabilities[
                    node_name
                ].sf(x)
        return node_probabilities

    def _base_node_failures(
        self, x, working_nodes, broken_nodes, own: Optional[dict] = None
    ) -> Dict[Any, np.ndarray]:
        """Per-node probability of failing by ``x``, from each model's own
        ``ff`` (which keeps a small one's precision, where one less its
        reliability would not), honouring the working/broken overrides.
        ``own`` gives them with no node held, where they have been worked
        out: the overrides alone are then applied."""
        node_failures: dict[Any, np.ndarray] = {}
        for node_name, model in self.reliabilities.items():
            if node_name in working_nodes:
                node_failures[node_name] = PerfectReliability.ff(x)
            elif node_name in broken_nodes:
                node_failures[node_name] = PerfectUnreliability.ff(x)
            elif own is not None:
                node_failures[node_name] = own[node_name]
            else:
                node_failures[node_name] = model_ff(model, x)
        return node_failures

    def _importance_inputs(
        self, x, working_nodes, broken_nodes, own: Optional[tuple] = None
    ) -> Tuple[Dict[Any, Any], Dict[Any, Any]]:
        """The nodes' reliabilities and probabilities of failing at ``x``
        that the importance measures are worked out from, with the working
        and broken nodes held (after checking them): the second from each
        model's own ``ff`` (see ``_base_node_failures``), so that a small
        one keeps its precision. ``own`` gives the two with no node held
        (this, of no nodes), for a measure that asks them with many sets
        of nodes held: the models are then evaluated once."""
        sf, ff = (self.node_sf(x), None) if own is None else own
        node_probabilities = self._probabilities_with_overrides(
            sf, working_nodes, broken_nodes
        )
        node_failures = self._base_node_failures(
            x, set(working_nodes or ()), set(broken_nodes or ()), ff
        )
        return node_probabilities, node_failures

    def _ccf_system_pair(
        self, p, q, working_nodes, broken_nodes, groups=None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The probabilities that the system works and that it fails with
        the common-cause groups (``groups``, the RBD's by default), at the
        nodes' probabilities of working ``p`` and of failing ``q``: sums
        over the groups' outcomes of products, so that a small one keeps
        its precision."""
        up, down = self._ccf_evaluation(
            p, q, set(working_nodes), set(broken_nodes), groups
        ).system()
        return np.atleast_1d(up), np.atleast_1d(down)

    def _ccf_group_sensitivity(
        self, group, x, working_nodes, broken_nodes, rel_step
    ) -> Dict[str, np.ndarray]:
        """The sensitivities of the system reliability at ``x`` to a
        common-cause group's parameters (see ``parameter_sensitivity``):
        its members' model's, each moved for every member at once (they
        carry one model), and its common-cause model's, named ``ccf_beta``,
        ``ccf_gamma``, ..., each by a central difference of the system's
        probabilities with the groups (see ``ccf_group_sensitivity``)."""
        p, q = self._importance_inputs(x, working_nodes, broken_nodes)
        groups = list(self.ccf_groups)
        index = next(i for i, g in enumerate(groups) if g is group)

        def system(members=None, model=None):
            given, failing = p, q
            if members is not None:
                works, fails = members
                given = {**p, **{m: works for m in group.members}}
                failing = {**q, **{m: fails for m in group.members}}
            trial = groups
            if model is not None:
                trial = list(groups)
                trial[index] = CCFGroup(group.members, model)
            return self._ccf_system_pair(
                given, failing, working_nodes, broken_nodes, trial
            )

        return ccf_group_sensitivity(
            system,
            group,
            lever_spec(self.reliabilities[group.members[0]]),
            x,
            rel_step,
        )

    def _ccf_measure(
        self,
        measure: str,
        x,
        working_nodes,
        broken_nodes,
        kind: str = "failure",
        fv_type: str = "c",
        method: str = "exact",
    ) -> Dict[Any, Union[float, np.ndarray]]:
        """An importance measure with common-cause groups, at ``x``:
        ``R(1_i)`` and ``R(0_i)`` are the system's reliability given that
        node ``i`` works and given that it has failed, and the measures
        follow from them as without groups.

        A group member works when neither its own failure nor a shock that
        strikes it has happened. Given its group's shock outcome (see
        ``_ccf_modules.group_outcomes``) the member is independent of every
        other node, so the system given its state is a sum over its
        group's outcomes of the outcome's probability times the member's
        and the system's given it, over the member's own, the other groups
        conditioned on within their modules (#219). A node outside the
        groups is independent of them, so its "given" values are the
        system's with it held working or failed. A member of a group
        written out as shock events (see ``_ccf_modules.Plan``) works
        while neither its own causes nor its shocks have fired. Every term
        is a product of probabilities, the system's worked out as for
        ``ff``, so a small one keeps its precision (see
        ``_ccf_modules.Evaluation.given``). Fussell-Vesely sums each
        outcome's numerators (see ``_fv_numerators``), the nodes being
        independent given it."""
        one_of("kind", kind, ("failure", "success"))
        if fv_type not in ("c", "p"):
            raise ValueError(
                "fv_type must be either 'c' (cut-set) or 'p' (path-set), "
                f"fv_type={fv_type!r} was given."
            )
        one_of("method", method, ("exact", "rare_event"))
        working, broken = self._held_nodes(working_nodes, broken_nodes)
        p, q = self._importance_inputs(x, working, broken)
        if measure == "fussell_vesely":
            shares = self._ccf_fv_numerators(
                p, q, working, broken, fv_type, method
            )
            _, Q = self._ccf_system_pair(p, q, working, broken)
            with np.errstate(divide="ignore", invalid="ignore"):
                return {node: shares[node] / Q for node in self.nodes}
        return self._ccf_measure_at(measure, p, q, working, broken, kind)

    def _ccf_measure_at(
        self, measure: str, p, q, working, broken, kind: str = "failure"
    ) -> Dict[Any, Union[float, np.ndarray]]:
        """``_ccf_measure`` (but Fussell-Vesely) at the nodes' given
        probabilities of working ``p`` and of failing ``q``."""
        evaluation = self._ccf_evaluation(p, q, working, broken)
        R, Q = (np.atleast_1d(value) for value in evaluation.system())
        out: Dict[Any, Union[float, np.ndarray]] = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            for node in self.nodes:
                given = evaluation.given((node,))
                (works, r1, q1), (fails, r0, q0) = (
                    given[True,],
                    given[False,],
                )
                if node not in evaluation.group_of:
                    works, fails = evaluation.p[node], evaluation.q[node]
                # From whichever end keeps its precision.
                birnbaum = np.where(Q <= R, q0 - q1, r1 - r0)
                if measure == "birnbaum":
                    value = birnbaum
                elif measure == "improvement":
                    value = fails * birnbaum
                elif measure == "raw":
                    value = q0 / Q
                elif measure == "rrw":
                    value = Q / q1
                elif kind == "failure":
                    value = birnbaum * fails / Q
                else:
                    value = birnbaum * works / R
                out[node] = np.asarray(value, dtype=float)
        return out

    @check_x
    def _ccf_pairs(self, x, working_nodes, broken_nodes) -> "Pairs":
        """The joint importance of each pair of nodes with common-cause
        groups, at ``x`` (#317): the system's reliability given each of
        the pair working and failed (see ``_ccf_measure``, and
        ``_ccf_modules.joint_importance``: two members of one group are
        conditioned on their joint state), ``R(1_i, 1_j) - R(1_i, 0_j) -
        R(0_i, 1_j) + R(0_i, 0_j)``; 0 for a pair with a node held."""
        working, broken = self._held_nodes(working_nodes, broken_nodes)
        p, q = self._importance_inputs(x, working, broken)
        evaluation = self._ccf_evaluation(p, q, working, broken)
        held = working | broken
        junctions = self._junctions()
        nodes = [node for node in self.nodes if node not in junctions]
        return Pairs.of(
            nodes,
            lambda i, j: (
                np.zeros(evaluation.shape)
                if i in held or j in held
                else _ccf_modules.joint_importance(evaluation, i, j)
            ),
        )

    def _validate_ccf_groups(self, ccf_groups) -> list:
        """Validate common-cause groups against the RBD structure.

        Members must be real, non-repeated component nodes (not the input or
        output node), each node in at most one group, and each group symmetric
        (identical component models). Returns the validated list.
        """
        from repyability.rbd.serialisation import serialise_model

        def check_member(member, group):
            if member not in self.reliabilities:
                raise ValueError(
                    f"CCF group member {member!r} is not a node in the RBD."
                )
            if member in (self.input_node, self.output_node):
                raise ValueError(
                    f"CCF group member {member!r} cannot be the input or "
                    "output node."
                )
            if member in self.repeated:
                raise ValueError(
                    f"CCF group member {member!r} cannot be a repeated "
                    "node."
                )

        return checked_groups(
            ccf_groups,
            check_member,
            lambda member: serialise_model(self.reliabilities[member]),
            lambda group: (
                f"CCF group {list(group.members)} is not symmetric: its "
                "members must carry identical component models."
            ),
        )

    def _capacity_models(self) -> dict:
        """``{node: model}`` for the nodes with no capacity entry whose model
        has a capacity distribution of its own: a ``DegradingNode``, a
        ``MarkovComponent`` with a capacity in each state, or a nested
        ``NonRepairableRBD`` with capacities."""
        return {
            node: model
            for node, model in self.reliabilities.items()
            if node not in self.capacity
            and node not in self.in_or_out
            and (
                isinstance(model, DegradingNode)
                or (
                    isinstance(model, MarkovComponent)
                    and model.capacity is not None
                )
                or (
                    isinstance(model, NonRepairableRBD)
                    and model._has_capacity()
                )
            )
        }

    def _ccf_system_probability(
        self,
        base_probabilities,
        working_nodes,
        broken_nodes,
        method,
        groups=None,
    ) -> np.ndarray:
        """Exact system reliability with common-cause groups, by conditioning
        on each group's shared-cause event.

        For each beta-factor group the shared cause either fires (probability
        ``beta * Q``, failing every member) or does not (each member fails only
        independently, reliability ``1 - (1 - beta) * Q``). Conditioning on the
        independent shared-cause events of every group and summing over the
        combinations gives the exact result. Each group is conditioned on
        only within the smallest module holding its members (#219, see
        ``_ccf_modules``), so groups in separate modules cost a sum each,
        not a product. ``beta = 0`` recovers the independent engine
        exactly. ``groups`` replaces the RBD's groups (see
        ``_ccf_outcomes``).
        """
        works, fails = self._ccf_evaluation(
            base_probabilities, None, working_nodes, broken_nodes, groups
        ).system()
        if structure_method(method) == "p":
            return np.atleast_1d(np.asarray(works, dtype=float))
        return np.atleast_1d(1.0 - np.asarray(fails, dtype=float))

    def _ccf_evaluation(
        self,
        base_probabilities,
        base_failures,
        working_nodes,
        broken_nodes,
        groups=None,
        structure=None,
    ) -> "_ccf_modules.Evaluation":
        """The system's probabilities at the nodes' ``base_probabilities``
        of working (and ``base_failures`` of failing, each node's own
        ``ff``, so that a small one keeps its precision; or one less the
        first), with the common-cause groups (``groups``, the RBD's by
        default) each conditioned on within the smallest module holding its
        members, or written out as shock events where those would multiply
        (#219, see ``_ccf_modules``). With ``structure`` (the structure the
        path and cut sets are read from, or its dual), over it, the groups
        conditioned on."""
        groups = self.ccf_groups if groups is None else groups
        self._require_ccf_free(working_nodes, broken_nodes, groups)
        p, q, size = self._node_pairs(base_probabilities, base_failures)
        return _ccf_modules.Evaluation(
            self._ccf_plan(groups, structure),
            groups,
            p,
            q,
            size,
            self._check_ccf_validity,
        )

    def _ccf_plan(self, groups, structure=None) -> "_ccf_modules.Plan":
        """How the groups are worked out (see ``_ccf_modules.Plan``) on
        ``structure``, by default the decomposition, whose groups may be
        written out as shock events: once for each structure and the
        groups' members and causes."""
        expand = structure is None
        structure = self._decomposition() if structure is None else structure
        key = (id(structure), _ccf_modules.Plan.key(groups), expand)
        cache = self._cache.kept("ccf_plans")
        entry = cache.get(key)
        if entry is None or entry[0] is not structure:
            plan = _ccf_modules.Plan(
                structure,
                groups,
                (
                    (lambda chosen: self._ccf_expanded(chosen, groups))
                    if expand
                    else None
                ),
            )
            entry = cache[key] = (structure, plan)
        return entry[1]

    def _ccf_expanded(self, chosen: dict, groups) -> Optional[Any]:
        """The diagram's structure with the causes of the groups ``chosen``
        (each group's, as the members each fails) written out as events of
        their own (#219): after each appearance of a member, one node for
        each cause that strikes it, every one a repeat of the cause
        (``_ccf_modules.Shock``), so that the member's place works while it
        does and none of those causes has fired. None if the structure is
        too meshed to work out."""
        graph = self.G.copy()
        aliases = dict(self._component_aliases())
        places: Dict[Any, list] = {}
        for node, target in aliases.items():
            places.setdefault(target, []).append(node)
        for g, sets in chosen.items():
            for member in groups[g].members:
                strikes = [
                    _ccf_modules.Shock(g, k)
                    for k, struck in enumerate(sets)
                    if member in struck
                ]
                for place in [member] + places.get(member, []):
                    successors = list(graph.successors(place))
                    graph.remove_edges_from((place, s) for s in successors)
                    last = place
                    for shock in strikes:
                        appearance = _ccf_modules.Struck(shock, place)
                        graph.add_node(appearance)
                        graph.add_edge(last, appearance)
                        aliases[appearance] = shock
                        last = appearance
                    graph.add_edges_from((last, s) for s in successors)
        structure = self._decompose_graph(graph, aliases)
        if isinstance(structure, GraphStructure):
            return None
        return structure

    def _ccf_fv_numerators(
        self, p, q, working, broken, fv_type: str, method: str
    ) -> Dict[Any, np.ndarray]:
        """The numerators of the Fussell-Vesely importances (see
        ``_fv_numerators``) with the common-cause groups: exactly, each
        group conditioned on within the smallest module holding its
        members (#219); as rare events, each set's probability of having
        failed over its groups' outcomes (see
        ``_ccf_modules.expected_product``)."""
        if method == "exact":
            structure = self._set_structure()
            if structure.always_works:
                failed: dict = {}
                size = self._node_arrays(p)[1]
            else:
                if fv_type == "p":
                    structure = structure.dual()
                evaluation = self._ccf_evaluation(
                    p, q, working, broken, structure=structure
                )
                failed = evaluation.failed_cut_sets()
                size = evaluation.shape
            zero = np.zeros(size)
            return {
                node: np.broadcast_to(
                    np.asarray(failed.get(node, zero), dtype=float), (size,)
                )
                for node in self.nodes
            }
        self._require_ccf_free(working, broken, self.ccf_groups)
        outcomes = _ccf_modules.group_outcomes(
            self.ccf_groups, p, q, self._check_ccf_validity
        )
        _, failing, size = self._node_pairs(p, q)
        if fv_type == "c":
            node_sets = self.get_min_cut_sets()
        else:
            node_sets = {
                frozenset(path_set)
                for path_set in self.get_min_path_sets(
                    include_in_out_nodes=False
                )
            }
        out: Dict[Any, np.ndarray] = {
            node: np.zeros(size) for node in self.nodes
        }
        for node_set in node_sets:
            value = np.broadcast_to(
                np.asarray(
                    _ccf_modules.expected_product(node_set, failing, outcomes),
                    dtype=float,
                ),
                (size,),
            )
            for node in node_set:
                out[node] = out[node] + value
        return out

    def _require_ccf_free(self, working_nodes, broken_nodes, groups) -> None:
        """Raise if a common-cause group's member is held working or
        broken."""
        forced = set(working_nodes or ()) | set(broken_nodes or ())
        for group in groups:
            if forced.intersection(group.members):
                raise NotImplementedError(
                    "Forcing a CCF group member via working_nodes / "
                    "broken_nodes is not supported yet."
                )

    def _ccf_conditions(
        self, base_probabilities, working_nodes, broken_nodes, groups=None
    ) -> Iterator[tuple]:
        """The combinations of the common-cause groups' shock outcomes (see
        ``_ccf_system_probability``): for each, its probability and the node
        reliabilities given it, under which the nodes are independent."""
        for weight, node_probabilities, _ in self._ccf_outcomes(
            base_probabilities, None, working_nodes, broken_nodes, groups
        ):
            yield weight, node_probabilities

    def _ccf_outcomes(
        self,
        base_probabilities,
        base_failures,
        working_nodes,
        broken_nodes,
        groups=None,
    ) -> Iterator[tuple]:
        """``_ccf_conditions``, with the nodes' probabilities of failing
        given each outcome too when ``base_failures`` (each node's own
        ``ff``) is given, so that a small one keeps its precision (else
        None). ``groups``, the RBD's groups by default, may give them other
        models (as a parameter's draws or perturbations do)."""
        groups = self.ccf_groups if groups is None else groups
        self._require_ccf_free(working_nodes, broken_nodes, groups)
        yield from shock_outcomes(
            groups, base_probabilities, base_failures, self._check_ccf_validity
        )

    def _check_ccf_validity(self, index: int, group, Q: np.ndarray) -> None:
        """Warn, once per group, when a group splitting the probability of
        failing is evaluated where a member's ``Q`` passes ``VALIDITY``."""
        warned = getattr(self, "_ccf_warned", None)
        if warned is None:
            warned = self._ccf_warned = set()
        if group.model.basis != "probability" or index in warned:
            return
        largest = float(np.nanmax(Q, initial=0.0))
        if largest > VALIDITY:
            warned.add(index)
            validity_warning(group, largest)

    def _require_ccf_states(self, state: Optional[dict] = None) -> None:
        """Raise where the condition-based methods (``sf_given_state``,
        ``remaining_life``, ``mean_residual_life``,
        ``importances_given_state``) cannot take the RBD's common-cause
        groups: a group splitting a probability (which says nothing of a
        member's age), and, given the validated ``state``, a group whose
        members are not all in one state. A group splitting the failure
        rate gives its shared causes a share of the members' hazard, which
        is one hazard only while the members are the same age."""
        for group in self.ccf_groups:
            if group.model.basis != "rate":
                raise NotImplementedError(
                    "Condition-based evaluation (sf_given_state / "
                    "remaining_life / mean_residual_life / "
                    "importances_given_state) does not take common-cause "
                    f"group {list(group.members)!r}, which splits a "
                    "probability of failing: that says nothing of a "
                    "member's age. For members of one age, split the "
                    f"failure rate ({group.model._by_rate()!r}); for "
                    "members of different ages, draw the shared cause as a "
                    "node in series with them (the guide's 'Common causes "
                    "with wear-out lives and ages'). sf()/ff() give the "
                    "reliability from new."
                )
            if state is None:
                continue
            given = [state.get(member) for member in group.members]
            for member, one in zip(group.members, given):
                if one is not None and one.start_probability != 1.0:
                    raise NotImplementedError(
                        f"Node {member!r} is in common-cause group "
                        f"{list(group.members)!r}, whose causes share its "
                        "members' hazard: its chance of failing to start is "
                        "no part of that, so its state takes no "
                        "start_probability. Draw its start as a node in "
                        "series with it, of a fixed probability of failing "
                        "(surpyval's FixedEventProbability)."
                    )
            if any(one != given[0] for one in given[1:]) or (
                given[0] is not None and not given[0].alive
            ):
                raise NotImplementedError(
                    "The members of common-cause group "
                    f"{list(group.members)!r} must be in one state for the "
                    "condition-based methods: alive, at one age (and of one "
                    "model and level, if given). The group's shared causes "
                    "take a share of the members' hazard, which is one "
                    "hazard only while the members are the same age; the "
                    "states given differ, or a member has failed. For "
                    "members of different ages, draw the shared cause as a "
                    "node in series with them, an exponential shock or a "
                    "repeated node (the guide's 'Common causes with "
                    "wear-out lives and ages')."
                )

    def _allocation_groups(self, nodes, options, ways) -> dict:
        """The common-cause group of each costed node in one, for redundancy
        allocation, after checking that its copies can join the group: its
        model a ``BetaFactor`` (whose ``beta`` holds at any size), with no
        component options (the members are identical) and active copies
        (the common cause of spares waiting cold is not modelled)."""
        group_of = {m: g for g in self.ccf_groups for m in g.members}
        for node, node_ways in zip(nodes, ways):
            group = group_of.get(node)
            if group is None:
                continue
            if not isinstance(group.model, BetaFactor):
                raise NotImplementedError(
                    f"Node {node!r} is in a common-cause group whose model, "
                    f"{group.model!r}, is for a group of "
                    f"{len(group.members)}: its copies would join the group, "
                    "and an MGL model's letters (an AlphaFactor model's "
                    "alpha factors) for a larger group are not known. Give "
                    "the group a BetaFactor model, whose beta "
                    "holds at any size, or leave its members out of costs."
                )
            if node in options:
                raise NotImplementedError(
                    f"Node {node!r} is in a common-cause group, whose "
                    "members are identical: its copies join the group as "
                    "copies of it, so it takes no component options."
                )
            if node_ways != ("active",):
                raise NotImplementedError(
                    f"Node {node!r} is in a common-cause group: its copies "
                    "join the group as active copies (the common cause of "
                    "spares waiting cold is not modelled), so its strategy "
                    "must be 'active'."
                )
        return {node: group_of[node] for node in nodes if node in group_of}

    def _require_free_of_groups(self, nodes) -> None:
        """Raise if a node chosen a component reliability, by
        reliability-redundancy allocation, is in a common-cause group: its
        reliability is the group's."""
        grouped = [
            node
            for node in nodes
            if any(node in g.members for g in self.ccf_groups)
        ]
        if grouped:
            raise NotImplementedError(
                f"Node(s) {grouped} are in a common-cause group, whose "
                "members carry one model: a member's component reliability "
                "is the group's, which reliability-redundancy allocation "
                "does not choose. Leave them out of uses."
            )

    def _require_time_varying(self) -> None:
        """Raise if the system reliability does not vary with time, so the
        time to a reliability is undefined."""
        if self.is_fixed:
            raise Refused(
                "System reliability does not vary with time (all nodes are "
                "fixed-probability); the time to a reliability is undefined."
            )

    def _require_replayable(self) -> None:
        """Raise unless every node's draws can be replayed from uniforms,
        as common random numbers (``compare``) need."""
        self._require_group_draws()
        for node in self._components():
            if row_sampler(self.reliabilities[node]) is None:
                raise NotImplementedError(
                    "Common random numbers need every node's draws to be "
                    "replayable from uniforms (surpyval parametric "
                    f"distributions and the composite nodes built from "
                    f"them); those of node {node!r} are not."
                )

    def _require_capacity_outside_groups(self) -> None:
        """Raise if a common-cause group member takes its capacity
        distribution from its own model, which the capacity analysis does
        not model."""
        grouped = {m for group in self.ccf_groups for m in group.members}
        own = grouped & set(self._capacity_models())
        if own:
            raise NotImplementedError(
                "The capacity analysis does not model a common-cause group "
                "whose members have capacity distributions of their own "
                f"(nodes {sorted(own, key=str)}): give them capacities "
                "instead."
            )

    @check_x
    def ff(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> Union[float, np.ndarray]:
        """System unreliability (failure probability) at time/s ``x``.

        The probability that the system has failed by ``x``: ``1 - sf(x)``,
        exact, and honouring common-cause groups and the working/broken
        nodes, as [`sf`][repyability.NonRepairableRBD.sf] does. It is
        worked out in its own right, from each node's probability of
        failing (its model's ``ff``), as a sum of products, so a small
        one keeps its full relative precision: a system that fails with
        probability ``1e-15`` gets ``1e-15``, where ``1 - sf(x)`` would
        lose it (``sf`` rounds to within ``1e-16`` of 1). A node's own
        precision limits it: a numerical one, such as a cold-standby group
        of non-exponential units (a convolution), is accurate to about
        ``1e-6``, so a smaller probability through it needs
        [`unreliability_interval`][repyability.NonRepairableRBD.unreliability_interval].

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (unreliability 0), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (unreliability 1), by default none.
        method : str, optional
            ``"p"`` or ``"c"``, as for ``sf``; both give the same result,
            computed the same way.

        Returns
        -------
        float or numpy.ndarray
            The system unreliability: a float for scalar ``x``, an array for
            array ``x``.

        Raises
        ------
        ValueError
            As for ``sf``.
        NotImplementedError
            As for ``sf``.

        Examples
        --------
        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {
        ...         "a": FixedEventProbability.from_params(0.1),
        ...         "b": FixedEventProbability.from_params(0.1),
        ...     },
        ... )
        >>> round(rbd.ff(), 4)
        0.01

        A small probability keeps its precision: three components in
        parallel, each failing with probability ``1e-6``, fail together
        with probability ``1e-18``:

        >>> rbd = NonRepairableRBD(
        ...     [("s", n) for n in "abc"] + [(n, "t") for n in "abc"],
        ...     {n: FixedEventProbability.from_params(1e-6) for n in "abc"},
        ... )
        >>> f"{rbd.ff():.6g}"
        '1e-18'
        """
        return self._sf_and_ff(
            x, working_nodes, broken_nodes, method, sf=False
        )[1]

    def _sf_and_ff(
        self, x, working_nodes, broken_nodes, method: str = "p", sf=True
    ) -> Tuple[Any, np.ndarray]:
        """The system's reliability (unless ``sf`` is false: then None) and
        unreliability at ``x``, after checking the arguments as ``sf``
        does. Each is a sum of products of the nodes' own reliabilities and
        failure probabilities (their models' ``sf`` and ``ff``), so that a
        small one of either keeps its precision; with common-cause groups,
        summed over their outcomes as for ``sf`` (``method`` changes
        nothing here)."""
        method = structure_method(method)
        working_nodes, broken_nodes = self._held_nodes(
            working_nodes, broken_nodes
        )

        node_probabilities = self._base_node_probabilities(
            x, working_nodes, broken_nodes
        )
        node_failures = self._base_node_failures(
            x, working_nodes, broken_nodes
        )
        if not self.ccf_groups:
            return self._system_probabilities(
                node_probabilities, node_failures, works=sf
            )
        up, down = self._ccf_evaluation(
            node_probabilities, node_failures, working_nodes, broken_nodes
        ).system()
        return (
            np.array(up, dtype=float) if sf else None,
            np.array(down, dtype=float),
        )

    def capacity_distribution(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> CapacityDistribution:
        """The exact distribution of the system's capacity at time/s ``x``.

        Each node carries its ``capacity`` (given when the RBD was built)
        while it works, at one level or several, and nothing once it has
        failed; the system's capacity is the most that can flow through the
        working nodes from the input to the output. A node given no
        capacity limits nothing, unless its model has capacities of its own
        (a ``DegradingNode``'s stages, or a nested RBD's capacities).
        With three pumps of half the demand each, one failure costs nothing
        and two cost half the output. The capacity is positive exactly when
        the system works, so the probability that it is positive is
        [`sf`][repyability.NonRepairableRBD.sf].

        The distribution is exact, from each node's reliability at ``x``,
        worked out as ``sf`` is (see
        [`RBD.system_capacity`][repyability.RBD.system_capacity]), and
        honours common-cause groups.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working, by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed, by default none.

        Returns
        -------
        CapacityDistribution
            The capacities the system can have, and their probabilities: one
            per level for a scalar ``x``, and one row per level and one
            column per time for an array. Its ``meets(demand)`` is the
            probability that the capacity meets a demand, and ``mean()`` the
            expected capacity.

        A node forced working is at the levels it can work at, in
        proportion to their probabilities at ``x``.

        Raises
        ------
        ValueError
            If no node has a capacity, ``x`` is omitted for a time-varying
            RBD, or a working/broken node is invalid (as for ``sf``).
        NotImplementedError
            If a working/broken node is a member of a common-cause group, or
            a member of one has a capacity distribution from its model.

        Examples
        --------
        Three pumps of 50 each in parallel, each 90% reliable at the time
        of interest, feeding a pipe that carries 120:

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> pump = FixedEventProbability.from_params(0.1)
        >>> pipe = FixedEventProbability.from_params(0.0)
        >>> plant = NonRepairableRBD(
        ...     [("in", "a"), ("in", "b"), ("in", "c"),
        ...      ("a", "pipe"), ("b", "pipe"), ("c", "pipe"),
        ...      ("pipe", "out")],
        ...     {"a": pump, "b": pump, "c": pump, "pipe": pipe},
        ...     capacity={"a": 50, "b": 50, "c": 50, "pipe": 120},
        ... )
        >>> capacity = plant.capacity_distribution()
        >>> capacity.levels.tolist()
        [0.0, 50.0, 100.0, 120.0]
        >>> round(capacity.meets(100), 4)  # two pumps or more
        0.972
        >>> round(capacity.mean, 2)
        113.13
        """
        x, scalar = _times(self, x)
        working_nodes, broken_nodes = self._held_nodes(
            working_nodes, broken_nodes
        )
        self._require_capacity()
        own = {}
        for node, model in self._capacity_models().items():
            distribution = model.capacity_distribution(x)
            own[node] = self._forced(
                (
                    distribution.levels,
                    np.atleast_2d(distribution.probabilities.T).T,
                ),
                node,
                working_nodes,
                broken_nodes,
            )
        self._require_capacity_outside_groups()
        base = self._base_node_probabilities(x, working_nodes, broken_nodes)
        conditions: Iterable[tuple] = (
            self._ccf_conditions(base, working_nodes, broken_nodes)
            if self.ccf_groups
            else [(1.0, base)]
        )
        levels, rows = [], []
        for weight, node_probabilities in conditions:
            arrays, size = self._node_arrays(node_probabilities)
            part = self._capacity_arrays(arrays, size, own)
            levels.append(part[0])
            rows.append(np.asarray(weight) * part[1])
        merged = _capacity.merged(np.concatenate(levels), np.vstack(rows))
        return CapacityDistribution(
            merged[0], merged[1][:, 0] if scalar else merged[1]
        )

    def sf_uncertainty(
        self,
        x: Optional[ArrayLike] = None,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """System reliability over plausible node models (parameter
        uncertainty).

        A node's model is estimated from data, so its parameters are
        uncertain: this is *epistemic* uncertainty, about what the model
        is, as opposed to the aleatory variability the model describes.
        Each of the ``n_draws`` draws gives every uncertain node a
        plausible model, and the system reliability at ``x`` is computed
        exactly for that draw (all draws at once, by the vectorised exact
        engine). The spread of the results, and its percentiles
        (``interval``), say how well the system reliability is known.

        RePyability does not fit models: the draws use what the fit, done
        in surpyval, provides. A node's uncertainty is one of:

        - ``"fit"``: its parameters are drawn from the normal approximation
          of its maximum-likelihood fit (surpyval's ``covariance()``), on
          the log scale for a parameter that must be positive and the
          logit scale for one in (0, 1), so that every draw is valid:
          the distribution's parameters and a limited failure population's
          ``lfp_p`` or a zero-inflated fit's ``f0``; an offset, which the
          covariance leaves out, keeps its fitted value, with a warning.
          For a node given a Bayesian fit, ``"fit"`` draws its posterior
          itself: each draw a posterior point picked by its probability
          (from the exact family of a conjugate posterior), the node in
          that draw the plain distribution at that point. The nominal
          value stays the posterior predictive's;
        - ``{parameter name: distribution}``: each named parameter is drawn
          from its distribution (anything with ``qf`` or ``ppf``, such as a
          surpyval or scipy.stats distribution), the others kept;
        - a list of models (e.g. refits to bootstrap resamples, or
          posterior draws, made in surpyval), drawn with replacement.

        Nodes of one population, such as identical pumps fitted to the
        same data, share their uncertainty: give them together as a tuple
        of node names, and each draw gives them the same model. Drawing
        them independently would understate the uncertainty, which is
        about the one population's parameters; so would drawing one and
        leaving the others as fitted, which is warned about when they hold
        the same model object.

        With common-cause groups, each draw is worked out as ``sf`` works
        it out, with the groups. A group's members carry one model, so
        their uncertainty is given together, in one tuple (of all of them,
        and perhaps others of their population). The group's common-cause
        model may be uncertain too: give the
        [`CCFGroup`][repyability.CCFGroup] itself as a key, with
        ``{parameter name: distribution}`` over its model's parameters
        (``"beta"``, an [`MGL`][repyability.MGL] model's ``"gamma"``,
        ``"delta"``, ..., an [`AlphaFactor`][repyability.AlphaFactor]
        model's ``"alpha_2"``, ...), each drawn in ``[0, 1]``, or a list
        of models (``BetaFactor``, ``MGL`` or ``AlphaFactor``, for the
        group's size and with its model's ``basis``), drawn with
        replacement. The common-cause models
        are drawn after the nodes', so the nodes' draws are the same
        whether or not they are uncertain.

        Parameters
        ----------
        x : array_like, optional
            Time/s, a number or an array. May be left out when every node
            model, and every drawn model, is a fixed probability.
        uncertainty : dict, optional
            ``{node or tuple of nodes: uncertainty}`` for the uncertain
            nodes, and ``{CCFGroup: uncertainty}`` for an uncertain
            common-cause model (see above). The other nodes and groups
            keep their models. By default, every node whose model is a
            surpyval fit with a parameter covariance, or a Bayesian fit,
            is drawn as ``"fit"``,
            the nodes that share one model object (or a common-cause group)
            together. Nodes with separate but equal fits are drawn apart,
            which understates the uncertainty if they are one estimate:
            give them together then.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) draws with pseudo-random numbers;
            ``"sobol"`` from the points of a scrambled Sobol sequence,
            which cover the parameters more evenly and shrink the error of
            the summaries for the same number of draws.

        Returns
        -------
        UncertaintyResult
            The system reliability of every draw (``samples``), the nominal
            value with the nodes' own models, and summaries: ``mean``,
            ``median``, ``std``, ``percentile`` and ``interval``, and what
            the band is (``band``: a credible band from Bayesian fits, a
            confidence band from fits' covariances (or an offset fit's
            refits to resampled data), ``"mixed"`` over
            both; see [`UncertaintyResult`][repyability.UncertaintyResult]).

        Raises
        ------
        ValueError
            If ``uncertainty`` is empty, names an unknown, input, output or
            repeated node, or names a node twice; if a tuple's nodes have
            different models; if an uncertainty cannot be drawn (e.g.
            ``"fit"`` for a model with no fitted covariance, or an unknown
            parameter); if a common-cause group's members are not given
            together, or its model's uncertainty is not one of the above;
            if ``n_draws`` is not a positive integer; or if ``x`` is left
            out for time-varying models.

        Examples
        --------
        Two pumps in parallel, of one type whose exponential failure rate
        is uncertain (known only to lie between 1 and 3 per 1000 h), in
        series with a valve. Both pumps share the one uncertain rate:

        >>> import scipy.stats as st
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> edges = [
        ...     ("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...     ("v", "t"),
        ... ]
        >>> models = {
        ...     "p1": surv.Exponential.from_params([0.002]),
        ...     "p2": surv.Exponential.from_params([0.002]),
        ...     "v": surv.FixedEventProbability.from_params(0.01),
        ... }
        >>> rbd = NonRepairableRBD(edges, models)
        >>> rate = {"failure_rate": st.uniform(0.001, 0.002)}
        >>> result = rbd.sf_uncertainty(
        ...     500, {("p1", "p2"): rate}, n_draws=10_000, seed=1
        ... )
        >>> round(result.nominal, 4)  # at the nominal rate, 2 per 1000 h
        0.5944
        >>> lower, upper = result.interval(0.9)
        >>> round(lower, 3), round(upper, 3)
        (0.409, 0.813)

        If the pumps share a tenth of their failure rate, and that fraction
        is itself uncertain, the group is given with a distribution over
        its ``beta``:

        >>> from repyability import BetaFactor, CCFGroup
        >>> group = CCFGroup(["p1", "p2"], BetaFactor(0.1, basis="rate"))
        >>> shared = NonRepairableRBD(edges, models, ccf_groups=[group])
        >>> result = shared.sf_uncertainty(
        ...     500,
        ...     {("p1", "p2"): rate, group: {"beta": st.beta(2, 18)}},
        ...     n_draws=10_000,
        ...     seed=1,
        ... )
        >>> round(result.nominal, 4)
        0.5803
        >>> lower, upper = result.interval(0.9)
        >>> round(lower, 3), round(upper, 3)
        (0.401, 0.795)
        """
        return self._probability_uncertainty(
            "sf", x, uncertainty, n_draws, seed, sampling
        )

    def _probability_uncertainty(
        self,
        of: str,
        x,
        uncertainty,
        n_draws: int,
        seed,
        sampling: str,
        argument: str = "x",
    ) -> UncertaintyResult:
        """``sf_uncertainty`` (``of="sf"``), and the same of the system's
        unreliability (``of="ff"``), each draw's worked out in its own
        right as ``ff`` works it out, so that a small one keeps its
        precision (``FaultTree.top_event_probability_uncertainty``).
        ``argument`` is the times' name in the method called."""
        drawn, drawn_groups, kind = self._uncertain_run(
            uncertainty, n_draws, seed, sampling
        )

        fixed = self.is_fixed and all(
            self._model_is_fixed(m) for ms in drawn.values() for m in ms
        )
        if x is None:
            if not fixed:
                raise ValueError(
                    f"{argument} is required: a node model's probability "
                    "depends on time."
                )
            x = 1.0
        scalar = np.ndim(x) == 0
        # Times of any shape, as ``sf`` takes them (#226): worked out
        # flat, and each draw's row put back in their shape.
        times = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        samples = self._quantity_samples(
            of, times, drawn, drawn_groups, n_draws
        )
        nominal = np.asarray(
            self.sf(times) if of == "sf" else self.ff(times), dtype=float
        )
        if scalar:
            return UncertaintyResult(
                samples=samples[:, 0],
                nominal=float(nominal.reshape(-1)[0]),
                n_draws=n_draws,
                band=kind,
            )
        return UncertaintyResult(
            samples=samples.reshape((n_draws,) + np.shape(x)),
            nominal=nominal.reshape(np.shape(x)),
            n_draws=n_draws,
            band=kind,
        )

    def _quantity_samples(
        self,
        of: str,
        value,
        drawn: Dict[Hashable, list],
        drawn_groups: list,
        n: int,
        upper_bound: Optional[float] = None,
        given: Optional[dict] = None,
    ) -> np.ndarray:
        """A quantity for each of ``n`` draws of the uncertain models
        (``drawn`` by node, and ``drawn_groups``, as ``_uncertain_draws``
        gives them), the others as they are: ``"sf"``, the system
        reliability at the times ``value`` (a row for each draw), or
        ``"ff"``, its unreliability; ``"mean"``, the MTTF;
        ``"time_to_reliability"``, the time the reliability falls to
        ``value``; ``"bx_life"``, the time by which ``value`` percent have
        failed. ``given``, for all but the first two, is what is known of
        the components now, as ``_from_now`` takes it."""
        if of in ("sf", "ff"):
            times = np.atleast_1d(np.asarray(value, dtype=float))

            def drawn_values(probability) -> dict:
                """Each node's ``probability`` (of its model) at the
                times, the draws' in turn."""
                out: dict = {}
                for node in self.nodes:
                    rows = [
                        np.broadcast_to(
                            np.asarray(probability(m), dtype=float),
                            times.shape,
                        )
                        for m in drawn.get(node, [self.reliabilities[node]])
                    ]
                    out[node] = (
                        np.concatenate(rows)
                        if node in drawn
                        else np.tile(rows[0], n)
                    )
                return out

            probabilities = drawn_values(lambda m: m.sf(times))
            failures = (
                None
                if of == "sf"
                else drawn_values(lambda m: model_ff(m, times))
            )
            if self.ccf_groups:
                return self._drawn_ccf_samples(
                    probabilities, failures, drawn_groups, n, len(times)
                )
            return np.asarray(
                (
                    self.system_probability(probabilities)
                    if failures is None
                    else self._system_unreliability(probabilities, failures)
                ),
                dtype=float,
            ).reshape(n, len(times))
        if of == "mean":
            samples = np.empty(n)
            for i in range(n):
                samples[i] = self._drawn_from_now(
                    drawn, i, drawn_groups, given
                ).mean()
            return samples
        value = np.asarray(value, dtype=float)
        targets = value if of == "time_to_reliability" else 1.0 - value / 100.0
        flat = np.atleast_1d(targets).ravel()
        out = np.empty((n, len(flat)))
        for i in range(n):
            now = self._drawn_from_now(drawn, i, drawn_groups, given)
            for j, target in enumerate(flat):
                out[i, j] = now.time_to(float(target), upper_bound)
        # A row of draws for each target, in its shape (#226).
        return (
            out[:, 0]
            if np.ndim(value) == 0
            else out.reshape((n,) + np.shape(value))
        )

    def _drawn_ccf_samples(
        self,
        probabilities: dict,
        failures: Optional[dict],
        drawn_groups: list,
        n_draws: int,
        size: int,
    ) -> np.ndarray:
        """The system reliability of every draw, with the common-cause
        groups: ``probabilities`` holds the nodes' reliabilities, ``size``
        times for each of the ``n_draws`` draws in turn; or, given the
        nodes' ``failures`` (their unreliabilities) too, the system's
        unreliability. The draws with the same common-cause models are
        worked out together."""
        together: Dict[tuple, list] = {}
        for i in range(n_draws):
            key = tuple(
                None if models is None else models[i]
                for models in drawn_groups
            )
            together.setdefault(key, []).append(i)

        def subset(values: dict, rows: list) -> dict:
            return {
                node: np.asarray(value, dtype=float)
                .reshape(n_draws, size)[rows]
                .reshape(-1)
                for node, value in values.items()
            }

        samples = np.empty((n_draws, size))
        for key, rows in together.items():
            groups = self._drawn_groups(drawn_groups, rows[0])
            p = subset(probabilities, rows)
            if failures is None:
                found = self._ccf_system_probability(
                    p, set(), set(), "p", groups
                )
            else:
                q = subset(failures, rows)
                _, found = self._ccf_system_pair(p, q, (), (), groups)
            samples[rows] = np.asarray(found, dtype=float).reshape(
                len(rows), size
            )
        return samples

    def mean_uncertainty(
        self,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        state: Optional[Dict[Hashable, NodeState]] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> UncertaintyResult:
        """The system's MTTF over plausible node models (parameter
        uncertainty).

        As [`sf_uncertainty`][repyability.NonRepairableRBD.sf_uncertainty]
        does for the reliability: each of the ``n_draws`` draws gives every
        uncertain node a plausible model, and the system's MTTF is worked
        out exactly for that draw, as ``mean`` works it out (the area under
        the draw's system reliability). The spread of the results says how
        well the MTTF is known from the data behind the models, which the
        simulation error of ``mean_time_to_failure_interval`` does not:
        that interval narrows with more simulations, this one only with
        more data.

        Parameters
        ----------
        uncertainty : dict, optional
            ``{node or tuple of nodes: uncertainty}`` for the uncertain
            nodes, as for ``sf_uncertainty``: ``"fit"``, ``{parameter
            name: distribution}`` or a list of models; nodes given together
            in a tuple share their draws. A common-cause group's model may
            be uncertain too, as for ``sf_uncertainty``. By default, every
            fitted node, as for ``sf_uncertainty``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) draws with pseudo-random numbers;
            ``"sobol"`` from the points of a scrambled Sobol sequence,
            which cover the parameters more evenly and shrink the error of
            the summaries for the same number of draws.
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}`` (or ``{node: age}``), the current state
            of some or all of the nodes, as for
            ``sf_given_state``: each draw's value is then from now. By
            default None: every node new.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working for good, as for ``sf``, by default
            none: a draw of one changes nothing.
        broken_nodes : Collection[Hashable], optional
            Nodes that have failed, likewise, by default none.

        Returns
        -------
        UncertaintyResult
            The MTTF of every draw (``samples``; ``inf`` for a draw in
            which the system may never fail), the exact MTTF with the
            nodes' own models (``nominal``), and summaries such as
            ``interval``.

        Raises
        ------
        ValueError
            As for ``sf_uncertainty``, or if every node is
            fixed-probability (the system has no lifetimes).
        NotImplementedError
            If a common-cause group splits a failure probability (the
            default basis), as for ``mean``: its model assumes a small
            one, while over a lifetime it runs to 1.

        Examples
        --------
        Two pumps of one type in parallel, whose exponential failure rate is
        known only to lie between 1 and 3 per 1000 h:

        >>> import scipy.stats as st
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> pump = surv.Exponential.from_params([0.002])
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "t"), ("p2", "t")],
        ...     {"p1": pump, "p2": pump},
        ... )
        >>> rate = {"failure_rate": st.uniform(0.001, 0.002)}
        >>> result = rbd.mean_uncertainty({("p1", "p2"): rate}, seed=1)
        >>> round(result.nominal, 6)  # 1.5 / 0.002
        750.0
        >>> lower, upper = result.interval(0.9)
        >>> round(lower), round(upper)
        (515, 1352)
        """
        given = self._given_to_draws(state, working_nodes, broken_nodes)
        nominal = self._exact_mean(**given)
        drawn, drawn_groups, kind = self._uncertain_run(
            uncertainty, n_draws, seed, sampling
        )
        samples = self._quantity_samples(
            "mean", None, drawn, drawn_groups, n_draws, given=given
        )
        return UncertaintyResult(
            samples=samples,
            nominal=nominal,
            n_draws=n_draws,
            band=kind,
        )

    @staticmethod
    def _given_to_draws(state, working_nodes, broken_nodes) -> dict:
        """What is known of the components now, for ``_from_now`` with each
        draw's models: refused where a state has a model of its own, whose
        uncertainty no draw would carry."""
        if isinstance(state, dict):
            for node, one in state.items():
                if getattr(one, "model", None) is not None:
                    raise ValueError(
                        f"The state of node {node!r} gives its unit a model "
                        "of its own, which the draws would take as certain. "
                        "Give that model as the node's own (in a diagram "
                        "built with it), and the state its age alone: the "
                        "draws are then of it."
                    )
        return {
            "state": state,
            "working_nodes": working_nodes,
            "broken_nodes": broken_nodes,
        }

    def time_to_reliability_uncertainty(
        self,
        target: ArrayLike,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        upper_bound: Optional[float] = None,
        state: Optional[Dict[Hashable, NodeState]] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> UncertaintyResult:
        """The time at which the system reliability falls to ``target``,
        over plausible node models (parameter uncertainty).

        Each of the ``n_draws`` draws gives every uncertain node a plausible
        model (see
        [`sf_uncertainty`][repyability.NonRepairableRBD.sf_uncertainty]),
        and the time is found exactly for that draw, as
        ``time_to_reliability`` finds it.

        Parameters
        ----------
        target : float or array_like
            The reliability level, in (0, 1), or levels: each a row
            of draws, from the same parameter draws.
        uncertainty : dict, optional
            ``{node or tuple of nodes: uncertainty}`` for the uncertain
            nodes, as for ``sf_uncertainty`` (by default, every fitted
            node).
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) draws with pseudo-random numbers;
            ``"sobol"`` from the points of a scrambled Sobol sequence,
            which cover the parameters more evenly and shrink the error of
            the summaries for the same number of draws.
        upper_bound : float, optional
            An upper bound for each draw's search, at which its reliability
            is below ``target``; found by doubling if None.
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}`` (or ``{node: age}``), the current state
            of some or all of the nodes, as for
            ``sf_given_state``: each draw's value is then from now. By
            default None: every node new.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working for good, as for ``sf``, by default
            none: a draw of one changes nothing.
        broken_nodes : Collection[Hashable], optional
            Nodes that have failed, likewise, by default none.

        Returns
        -------
        UncertaintyResult
            The time of every draw (``samples``), the time with the nodes'
            own models (``nominal``), and summaries such as ``interval``.

        Raises
        ------
        ValueError
            If ``target`` is not in (0, 1), the RBD is fixed-probability,
            a draw's reliability starts below ``target`` or cannot be
            bracketed, or as for ``sf_uncertainty``.

        Examples
        --------
        A pump fitted (in surpyval) to 20 failure times: the time to 90%
        reliability, over the fit's uncertainty:

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> times = surv.Weibull.from_params([100, 2]).qf(
        ...     np.linspace(0.025, 0.975, 20)
        ... )
        >>> rbd = NonRepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {"pump": surv.Weibull.fit(times)},
        ... )
        >>> result = rbd.time_to_reliability_uncertainty(
        ...     0.9, {"pump": "fit"}, seed=0
        ... )
        >>> round(result.nominal, 2)
        33.64
        >>> lower, upper = result.interval(0.9)
        >>> round(lower, 1), round(upper, 1)
        (21.6, 49.3)
        """
        self._require_time_varying()
        targets = np.asarray(target, dtype=float)
        if not np.all((targets > 0.0) & (targets < 1.0)):
            raise ValueError(
                "target reliability must be in (0, 1) (or an array of "
                f"such), got {target!r}."
            )
        given = self._given_to_draws(state, working_nodes, broken_nodes)
        nominal = self._from_now(**given).time_to(target, upper_bound)
        drawn, drawn_groups, kind = self._uncertain_run(
            uncertainty, n_draws, seed, sampling
        )
        samples = self._quantity_samples(
            "time_to_reliability",
            target,
            drawn,
            drawn_groups,
            n_draws,
            upper_bound,
            given,
        )
        return UncertaintyResult(
            samples=samples, nominal=nominal, n_draws=n_draws, band=kind
        )

    def bx_life_uncertainty(
        self,
        x: ArrayLike,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        upper_bound: Optional[float] = None,
        state: Optional[Dict[Hashable, NodeState]] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> UncertaintyResult:
        """The Bx life, the time by which ``x`` percent of systems have
        failed (the B10 life for ``x = 10``), over plausible node models
        (parameter uncertainty).

        ``time_to_reliability_uncertainty(1 - x / 100, ...)``: see
        [`time_to_reliability_uncertainty`][repyability.NonRepairableRBD.time_to_reliability_uncertainty].

        Parameters
        ----------
        x : float or array_like
            The percentage failed, in (0, 100), or percentages: each
            a row of draws, from the same parameter draws.
        uncertainty : dict, optional
            ``{node or tuple of nodes: uncertainty}`` for the uncertain
            nodes, as for ``sf_uncertainty`` (by default, every fitted
            node).
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seed for the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) draws with pseudo-random numbers;
            ``"sobol"`` from the points of a scrambled Sobol sequence,
            which cover the parameters more evenly and shrink the error of
            the summaries for the same number of draws.
        upper_bound : float, optional
            An upper bound for each draw's search, found by doubling if
            None.
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}`` (or ``{node: age}``), the current state
            of some or all of the nodes, as for
            ``sf_given_state``: each draw's value is then from now. By
            default None: every node new.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working for good, as for ``sf``, by default
            none: a draw of one changes nothing.
        broken_nodes : Collection[Hashable], optional
            Nodes that have failed, likewise, by default none.

        Returns
        -------
        UncertaintyResult
            The Bx life of every draw, the nominal one, and their
            summaries.

        Raises
        ------
        ValueError
            If ``x`` is not in (0, 100), or as for
            ``time_to_reliability_uncertainty``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> times = surv.Weibull.from_params([100, 2]).qf(
        ...     np.linspace(0.025, 0.975, 20)
        ... )
        >>> rbd = NonRepairableRBD(
        ...     [("s", "pump"), ("pump", "t")],
        ...     {"pump": surv.Weibull.fit(times)},
        ... )
        >>> b10 = rbd.bx_life_uncertainty(10, {"pump": "fit"}, seed=0)
        >>> round(b10.nominal, 2)  # the same as the time to 90% reliability
        33.64
        """
        percent = np.asarray(x, dtype=float)
        if not np.all((percent > 0.0) & (percent < 100.0)):
            raise ValueError(
                "x must be a percentage in (0, 100) (or an array of such), "
                f"got {x!r}."
            )
        return self.time_to_reliability_uncertainty(
            (
                1.0 - percent / 100.0
                if percent.ndim
                else 1.0 - float(percent) / 100.0
            ),
            uncertainty,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
            upper_bound=upper_bound,
            state=state,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
        )

    def uncertainty_importance(
        self,
        x: Optional[ArrayLike] = None,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        of: str = "sf",
        method: str = "delta",
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
        rel_step: float = 1e-4,
        upper_bound: Optional[float] = None,
    ) -> UncertaintyImportance:
        """Which input's parameter uncertainty makes a system quantity
        uncertain: each uncertain input's share of the quantity's variance,
        the inputs as for ``sf_uncertainty``.

        In the guide's Greeks it is *vega*: whose uncertainty widens the answer
        (see [Sensitivities: the Greeks](../guide/greeks.md)).

        ``of`` is the quantity: ``"sf"``, the reliability at the time/s
        ``x`` (as ``sf_uncertainty``); ``"mean"``, the MTTF (as
        ``mean_uncertainty``; no ``x``); ``"bx_life"``, the time by which
        ``x`` percent have failed; ``"time_to_reliability"``, the time the
        reliability falls to ``x``.

        ``method="delta"`` (the default) linearises the quantity in the
        inputs' parameters: ``Var(Q) ~ sum_k g_k^T Sigma_k g_k``, ``g_k``
        its gradient in input ``k``'s parameters (central differences of
        the exact quantity, with the parameters moved by ``rel_step`` of
        themselves) and ``Sigma_k`` their covariance: a fit's (surpyval's
        ``covariance()``) for ``"fit"``, or the variances of the distributions
        given. The inputs are independent, so each one's part is its own
        term and the shares add up to 1. A list of models has no
        parameters to move, nor a Bayesian fit one value of them (its
        posterior need not be near a normal): they need
        ``method="sobol"``.

        ``method="sobol"`` draws the inputs as ``sf_uncertainty`` does and
        estimates the variance-based (Sobol) indices: ``n_draws`` draws of
        two independent sets, and one more set for each input with it
        taken from the second (Jansen's estimators), ``n_draws * (inputs +
        2)`` evaluations in all. It
        takes the nonlinearity and the inputs' interactions in, at the
        cost of sampling error, which shrinks as ``1/sqrt(n_draws)`` (with
        few draws, a first-order estimate can even pass its total).

        Parameters
        ----------
        x : array_like, optional
            What the quantity takes: the time/s for ``"sf"``, the
            percentage for ``"bx_life"``, the reliability for
            ``"time_to_reliability"``; none for ``"mean"``.
        uncertainty : dict, optional
            ``{node or tuple of nodes: uncertainty}``, and ``{CCFGroup:
            uncertainty}``, as for ``sf_uncertainty``: by default, every
            fitted node.
        of : str, optional
            ``"sf"`` (the default), ``"mean"``, ``"bx_life"`` or
            ``"time_to_reliability"``.
        method : str, optional
            ``"delta"`` (the default) or ``"sobol"``.
        n_draws : int, optional
            With ``method="sobol"``, the draws of each set, by default
            1000.
        seed : int, optional
            With ``method="sobol"``, the seed of the draws.
        sampling : str, optional
            With ``method="sobol"``, ``"random"`` (the default) or
            ``"sobol"``: the draws' two sets from the points of a scrambled
            Sobol sequence, each from dimensions of its own, which shrinks
            the indices' sampling error for the same number of draws.
        rel_step : float, optional
            With ``method="delta"``, the parameters' step, as a fraction of
            each (one-sided at a bound of its range), by default ``1e-4``.
        upper_bound : float, optional
            For ``"bx_life"`` and ``"time_to_reliability"``, as for
            ``time_to_reliability``.

        Returns
        -------
        UncertaintyImportance
            The ``method``, the quantity's ``variance``, and each input's
            ``first_order`` and ``total`` shares, by the key it was given
            under: floats, or arrays for an array of times.

        Raises
        ------
        ValueError
            For an unknown ``of`` or ``method``, an ``x`` the quantity
            does not take, a list of models with the delta method, or as
            ``sf_uncertainty`` and the quantity's own method do.

        Examples
        --------
        A pump, fitted to 10 failures, in series with a valve fitted to 40:
        the pump's estimate is the vaguer, and most of the system's
        uncertainty is its.

        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> def fitted(scale, n):
        ...     u = (np.arange(n) + 0.5) / n
        ...     return surv.Weibull.fit(scale * (-np.log(1 - u)) ** 0.5)
        >>> rbd = NonRepairableRBD(
        ...     [("s", "pump"), ("pump", "valve"), ("valve", "t")],
        ...     {"pump": fitted(100, 10), "valve": fitted(120, 40)},
        ... )
        >>> parts = rbd.uncertainty_importance(50)
        >>> {n: round(share, 2) for n, share in parts.first_order.items()}
        {'pump': 0.86, 'valve': 0.14}
        """

        quantities = ("sf", "mean", "bx_life", "time_to_reliability")
        if of not in quantities:
            raise ValueError(
                f"of must be one of {list(quantities)}, got {of!r}."
            )
        one_of("method", method, ("delta", "sobol"))
        value = self._uncertain_quantity(of, x)
        sources, ccf_specs = self._uncertainty_sources(uncertainty)
        keys = [key for key, _, _ in sources] + [
            ccf_specs[i][0] for i in sorted(ccf_specs)
        ]
        if method == "delta":
            parts = []
            configurations: List[Tuple[int, Any]] = [(-1, None)]
            varied = []

            def vary():
                for key, members, spec in sources:
                    label = input_label("node", members)
                    model = self.reliabilities[members[0]]
                    varied.append(varied_parameters(model, spec, label))

            gathered(vary)
            for i in sorted(ccf_specs):
                varied.append(
                    varied_ccf_parameters(self.ccf_groups[i], ccf_specs[i][1])
                )
            # Each input's parameters, each moved up and down (or one way
            # at a bound): one configuration of the models for each.
            steps = []
            for k, (positions, values, _, bounds) in enumerate(varied):
                for j, (centre, (lower, upper)) in enumerate(
                    zip(values, bounds)
                ):
                    h = rel_step * max(abs(float(centre)), 1e-8)
                    up, down = centre + h, centre - h
                    if upper is not None and up >= upper:
                        up = centre
                    if lower is not None and down <= lower:
                        down = centre
                    steps.append((k, j, up, down))
                    configurations += [(k, (j, up)), (k, (j, down))]
            drawn, drawn_groups = self._configured_models(
                sources, ccf_specs, varied, configurations
            )
            samples = self._quantity_samples(
                of,
                value,
                drawn,
                drawn_groups,
                len(configurations),
                upper_bound,
            )
            samples = samples.reshape(len(configurations), -1)
            gradients = [
                np.zeros((len(values), samples.shape[1]))
                for _, values, _, _ in varied
            ]
            for s, (k, j, up, down) in enumerate(steps):
                rise = samples[1 + 2 * s] - samples[2 + 2 * s]
                gradients[k][j] = rise / (up - down)
            for (_, _, covariance, _), g in zip(varied, gradients):
                parts.append(np.einsum("it,ij,jt->t", g, covariance, g))
            variance = np.sum(parts, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                shares = [
                    np.where(variance > 0.0, part / variance, np.nan)
                    for part in parts
                ]
            first = total = dict(zip(keys, shares))
        else:
            first, total, variance = self._sobol_indices(
                of,
                value,
                uncertainty,
                sources,
                ccf_specs,
                n_draws,
                seed,
                upper_bound,
                keys,
                sampling,
            )
        scalar = of != "sf" or x is None or np.ndim(x) == 0

        def shaped(values):
            values = np.asarray(values, dtype=float).reshape(-1)
            if scalar:
                return float(values[0])
            return values.reshape(np.shape(np.asarray(x)))

        return UncertaintyImportance(
            method=method,
            variance=shaped(variance),
            first_order={key: shaped(v) for key, v in first.items()},
            total={key: shaped(v) for key, v in total.items()},
        )

    def _uncertain_quantity(self, of: str, x):
        """``uncertainty_importance``'s ``x`` for the quantity ``of``,
        checked: the times for ``"sf"`` (1 for a fixed-probability RBD left
        without), none for ``"mean"``, a target reliability for the
        others."""
        if of == "sf":
            if x is None:
                if not self.is_fixed:
                    raise ValueError(
                        "x is required: a node model's probability depends "
                        "on time."
                    )
                return np.ones(1)
            return np.atleast_1d(np.asarray(x, dtype=float))
        if of == "mean":
            if x is not None:
                raise ValueError("x is not taken for the MTTF (of='mean').")
            self._require_lifetimes()
            return None
        self._require_time_varying()
        if x is None or np.ndim(x) != 0:
            raise ValueError(
                f"of={of!r} needs a number x: the "
                + ("percentage failed." if of == "bx_life" else "reliability.")
            )
        if of == "bx_life":
            if not 0.0 < float(x) < 100.0:
                raise ValueError("x must be a percentage in (0, 100).")
            return float(x)
        if not 0.0 < float(x) < 1.0:
            raise ValueError("target reliability must be in (0, 1).")
        return float(x)

    def _configured_models(self, sources, ccf_specs, varied, configurations):
        """The models of each configuration of the delta method: all
        nominal (``(-1, None)``), or input ``k``'s parameter ``j`` moved to
        a value (``(k, (j, value))``), as ``_quantity_samples`` takes
        them."""

        groups = sorted(ccf_specs)
        drawn: Dict[Hashable, list] = {}
        for k, (_, members, _) in enumerate(sources):
            model = self.reliabilities[members[0]]
            positions = varied[k][0]
            values = model_values(model)
            label = input_label("node", members)
            models = []
            for which, move in configurations:
                if which != k:
                    models.append(model)
                    continue
                j, moved = move
                changed = values.copy()
                changed[positions[j]] = moved
                models.append(moved_model(model, changed, label))
            for node in members:
                drawn[node] = carried(models, model, self.reliabilities[node])
        drawn_groups: list = [None] * len(self.ccf_groups)
        for offset, i in enumerate(groups):
            k = len(sources) + offset
            group = self.ccf_groups[i]
            names = varied[k][0]
            models = []
            for which, move in configurations:
                if which != k:
                    models.append(group.model)
                    continue
                j, moved = move
                models.append(
                    with_ccf_parameters(group.model, {names[j]: moved})
                )
            drawn_groups[i] = models
        return drawn, drawn_groups

    def _sobol_indices(
        self,
        of,
        value,
        uncertainty,
        sources,
        ccf_specs,
        n_draws,
        seed,
        upper_bound,
        keys,
        sampling="random",
    ):
        """The first-order and total Sobol indices of each input (Jansen's
        estimators, 1999), and the quantity's variance, from two
        independent sets of ``n_draws`` draws and one more set for each
        input with it taken from the second (see
        ``uncertainty_importance``)."""
        drawn, drawn_groups = self._uncertain_draws(
            uncertainty, n_draws, seed, sampling, paired=True
        )
        n = n_draws

        def half(models, second: bool):
            return (
                None
                if models is None
                else models[n:] if second else (models[:n])
            )

        a = {node: half(models, False) for node, models in drawn.items()}
        b = {node: half(models, True) for node, models in drawn.items()}
        a_groups = [half(models, False) for models in drawn_groups]
        b_groups = [half(models, True) for models in drawn_groups]

        def quantity(models, groups):
            return self._quantity_samples(
                of, value, models, groups, n, upper_bound
            ).reshape(n, -1)

        y_a, y_b = quantity(a, a_groups), quantity(b, b_groups)
        variance = np.var(np.concatenate([y_a, y_b]), axis=0, ddof=1)
        first, total = {}, {}
        inputs = [("nodes", members) for _, members, _ in sources] + [
            ("group", i) for i in sorted(ccf_specs)
        ]
        for key, (kind, which) in zip(keys, inputs):
            mixed, mixed_groups = dict(a), list(a_groups)
            if kind == "nodes":
                for node in which:
                    mixed[node] = b[node]
            else:
                mixed_groups[which] = b_groups[which]
            y_ab = quantity(mixed, mixed_groups)
            # Jansen's: the second set and the mixed one share only this
            # input, the first and the mixed one all but it.
            with np.errstate(divide="ignore", invalid="ignore"):
                first[key] = np.where(
                    variance > 0.0,
                    1.0 - 0.5 * np.mean((y_b - y_ab) ** 2, axis=0) / variance,
                    np.nan,
                )
                total[key] = np.where(
                    variance > 0.0,
                    0.5 * np.mean((y_a - y_ab) ** 2, axis=0) / variance,
                    np.nan,
                )
        return first, total, variance

    def _uncertain_draws(
        self,
        uncertainty,
        n_draws: int,
        seed,
        sampling: str = "random",
        paired: bool = False,
    ) -> Tuple[Dict[Hashable, list], list]:
        """``n_draws`` plausible models for each uncertain node, after
        checking ``uncertainty`` and ``n_draws`` (see ``sf_uncertainty``):
        the nodes given together share their models. And, for each
        common-cause group, ``n_draws`` plausible common-cause models, or
        None if its model is certain. ``paired``: two independent sets of
        ``n_draws``, one after the other (for the Sobol indices). With
        ``sampling="sobol"`` (#200), the draws are the points of a
        scrambled Sobol sequence, a pair's two sets from dimensions of
        their own (see ``uncertainty``)."""

        check_draws(n_draws)
        sources, ccf_specs = self._uncertainty_sources(uncertainty)
        return self._draws_of(
            sources, ccf_specs, n_draws, seed, sampling, paired
        )

    def _draws_of(
        self,
        sources,
        ccf_specs,
        n_draws: int,
        seed,
        sampling: str = "random",
        paired: bool = False,
    ) -> Tuple[Dict[Hashable, list], list]:
        """``_uncertain_draws`` of the inputs ``_uncertainty_sources``
        gave."""

        def draw(n: int, source) -> Tuple[Dict[Hashable, list], list]:
            drawn: Dict[Hashable, list] = {}
            for _, members, spec in sources:
                label = input_label("node", members)
                first = self.reliabilities[members[0]]
                models = draw_models(first, spec, n, source, label)
                for node in members:
                    drawn[node] = carried(
                        models, first, self.reliabilities[node]
                    )
            # The common-cause models after the nodes', so that the nodes'
            # draws are the same whether or not they are uncertain.
            groups: list = [
                (
                    draw_ccf_models(group, ccf_specs[i][1], n, source)
                    if i in ccf_specs
                    else None
                )
                for i, group in enumerate(self.ccf_groups)
            ]
            return drawn, groups

        def join(first, second):
            return (
                {node: first[0][node] + second[0][node] for node in first[0]},
                [
                    None if a is None else a + b
                    for a, b in zip(first[1], second[1])
                ],
            )

        return draw_with(draw, n_draws, seed, sampling, paired, join)

    def _uncertainty_sources(
        self, uncertainty
    ) -> Tuple[List[Tuple[Any, tuple, Any]], Dict[int, Tuple[Any, Any]]]:
        """The uncertain inputs, checked (see ``sf_uncertainty``): for each
        node or tuple of nodes given, its key, its nodes and its
        uncertainty; and for each common-cause group whose model is
        uncertain, by its index, its key and its uncertainty. By default,
        every fitted node (``_fitted_uncertainty``). Given, a node drawn
        without other nodes holding the same model object, which are left
        as they are, is warned about (#214)."""
        given = uncertainty is not None
        if uncertainty is None:
            uncertainty = self._fitted_uncertainty()
            if not uncertainty:
                raise ValueError(
                    "No node's model is a surpyval fit with a parameter "
                    "covariance, or a Bayesian fit, which the uncertainty "
                    "is drawn from by default: give the uncertain nodes, "
                    "uncertainty={node: 'fit'} or {node: {parameter: "
                    "distribution}}, for example."
                )
        if not uncertainty:
            raise ValueError(
                "Give the uncertain nodes: uncertainty={node: 'fit'}, for "
                "example."
            )
        models = {node: self.reliabilities[node] for node in self.nodes}
        sources, ccf_specs = checked_sources(
            uncertainty, models, self.ccf_groups, self.repeated
        )
        if given:
            own = {n: m for n, m in models.items() if n not in self.repeated}
            warn_half_named(
                sources, own, functools.partial(input_label, "node")
            )
        return sources, ccf_specs

    def _fitted_uncertainty(self) -> Dict[Hashable, str]:
        """The uncertainty drawn when none is given (#184): ``"fit"`` for
        every component whose model is a surpyval fit with a parameter
        covariance, the nodes that share one model object, or one
        common-cause group, given together, so that they share their
        draws (see ``uncertainty.fitted_together``)."""
        return fitted_together(
            {
                node: self.reliabilities[node]
                for node in self.nodes
                if node not in self.repeated
            },
            (group.members for group in self.ccf_groups),
        )

    def _band(self, sources, ccf_specs) -> str:
        """What the band over draws of the inputs ``_uncertainty_sources``
        gave is (``uncertainty.band``): credible, confidence, given or
        mixed."""
        return band(
            [
                input_band(self.reliabilities[members[0]], spec)
                for _, members, spec in sources
            ]
            + [GIVEN] * len(ccf_specs)
        )

    def _uncertain_run(
        self, uncertainty, n_draws: int, seed, sampling: str
    ) -> Tuple[Dict[Hashable, list], list, str]:
        """``_uncertain_draws``'s draws, and what their band is
        (``_band``)."""
        check_draws(n_draws)
        sources, ccf_specs = self._uncertainty_sources(uncertainty)
        drawn, groups = self._draws_of(
            sources, ccf_specs, n_draws, seed, sampling
        )
        return drawn, groups, self._band(sources, ccf_specs)

    def _drawn_groups(self, drawn_groups: list, i: int) -> Optional[list]:
        """The common-cause groups of draw ``i`` (see ``_uncertain_draws``),
        or None without groups."""
        if not self.ccf_groups:
            return None
        return [
            group if models is None else CCFGroup(group.members, models[i])
            for group, models in zip(self.ccf_groups, drawn_groups)
        ]

    def _drawn_from_now(
        self,
        drawn: Dict[Hashable, list],
        i: int,
        drawn_groups: list,
        given: Optional[dict],
    ) -> FromNow:
        """The system from now with draw ``i``'s models for the uncertain
        nodes and common-cause groups (see ``_uncertain_draws``), and what
        is ``given`` of its components (see ``_from_now``)."""
        models = {
            node: drawn[node][i] if node in drawn else self.reliabilities[node]
            for node in self.nodes
        }
        groups = self._drawn_groups(drawn_groups, i)
        return self._from_now(**(given or {}), models=models, groups=groups)

    def _with_lives(self, lives: Mapping[Hashable, Any]) -> "NonRepairableRBD":
        """This diagram built again with ``lives`` in place of the models
        of the nodes they name, leaving out those it does not have; itself
        where it has none of them."""
        given = self._init_args
        own = {n: m for n, m in lives.items() if n in given["reliabilities"]}
        if not own:
            return self
        return type(self)(
            **{**given, "reliabilities": {**given["reliabilities"], **own}}
        )

    @staticmethod
    def _same_model(a, b) -> bool:
        """Whether two node models are the same: one object, the same
        distribution with the same parameters, or two node models of
        RePyability's (a standby group, a repeated node, ...) that save the
        same way, as two equal standby groups do (#179)."""
        if a is b:
            return True
        if is_mixture(a) or is_mixture(b):
            # Its dist is its components' alone, and its p their
            # responsibilities (#227).
            return (
                is_mixture(a)
                and is_mixture(b)
                and a.dist.name == b.dist.name
                and np.array_equal(
                    np.asarray(a.params, float), np.asarray(b.params, float)
                )
                and np.array_equal(np.ravel(a.w), np.ravel(b.w))
            )
        name_a = getattr(getattr(a, "dist", None), "name", None)
        name_b = getattr(getattr(b, "dist", None), "name", None)
        if name_a is None and name_b is None:
            return NonRepairableRBD._saved_alike(a, b)
        if name_a != name_b:
            return False
        params_a = np.ravel(np.asarray(getattr(a, "params", []), float))
        params_b = np.ravel(np.asarray(getattr(b, "params", []), float))
        return (
            params_a.shape == params_b.shape
            and bool(np.all(params_a == params_b))
            and lfp_p(a) == lfp_p(b)
            and hazard_ratio(a) == hazard_ratio(b)
            and all(
                getattr(a, extra, None) == getattr(b, extra, None)
                for extra in ("gamma", "f0")
            )
        )

    @staticmethod
    def _saved_alike(a, b) -> bool:
        """Whether two node models of one kind save the same way (neither
        a surpyval distribution); False for one that does not save."""
        from repyability.rbd.serialisation import serialise_model

        if type(a) is not type(b):
            return False
        try:
            return serialise_model(a) == serialise_model(b)
        except (NotImplementedError, TypeError, ValueError, AttributeError):
            return False

    def allocate_redundancy(
        self,
        costs: Dict[
            Hashable,
            Union[float, Dict[Hashable, float], Sequence[ComponentOption]],
        ],
        *,
        budget: Union[float, Dict[Hashable, float], None] = None,
        target: Optional[float] = None,
        minimise: Optional[Hashable] = None,
        t: Optional[float] = None,
        max_units: Union[int, Dict[Hashable, int], None] = None,
        required: Union[int, Dict[Hashable, int], None] = None,
        strategy: Union[str, Dict[Hashable, str]] = "active",
        switching_probability: Union[float, Dict[Hashable, float]] = 1.0,
        start_probability: Union[float, Dict[Hashable, float]] = 1.0,
        mixing: bool = True,
        method: str = "exact",
    ) -> RedundancyAllocation:
        """Choose how many redundant copies of each node to fit.

        Solves the Redundancy Allocation Problem: pick how many independent
        copies of each node in ``costs`` to fit in active parallel, to either

        - maximise system reliability within the ``budget``, or
        - minimise total cost with system reliability at least ``target``
          (and within the ``budget``, if one is also given).

        A copy may use one resource (a number: its cost) or several (a dict
        such as ``{"cost": 4000, "weight": 12}``, as in Fyffe, Hines & Lee,
        1968), and the budget then limits each resource it names. A node
        may also be given a choice of component types, a list of
        [`ComponentOption`][repyability.ComponentOption] with their own
        reliabilities and costs: its copies are then all of one type or,
        with ``mixing``, any combination of types (Coit & Smith, 1996).
        Copies of reliabilities ``p_1, ..., p_n`` in active parallel have
        reliability ``1 - (1 - p_1) ... (1 - p_n)`` (``1 - (1 - p) ** n``
        for ``n`` identical copies); a node may instead need several of its
        copies working (``required``, k-out-of-n: Coit & Liu, 2000), and its
        spares may be cold standby rather than active (``strategy``: Coit,
        2001), or either, whichever is better (Coit, 2003). The system
        reliability of each candidate allocation is computed exactly from
        its nodes' reliabilities, so any RBD structure works; only a cold
        standby node's own reliability may be simulated (see
        ``strategy``). Nodes not in ``costs`` stay as they are.
        Reliability is evaluated at the single mission time ``t``.

        With common-cause groups, a copy of a member joins its group, so the
        shared cause fails it too, and each design is scored exactly over
        the groups' outcomes. A ``BetaFactor`` group's ``beta`` holds at
        any size, so its members can be copied: active copies of their own
        model (with any number of them ``required``). An ``MGL`` or
        ``AlphaFactor`` model's parameters are for its group's size, so
        copies of its member are refused, as are options and cold
        spares for a member.

        ``method="exact"`` returns a proven optimum. When every costed node
        is in series with the rest of the system (it lies on every path, as
        in the textbook series of subsystems), the system reliability is the
        product of the costed nodes' reliabilities and the rest's, and a
        dynamic program over the nodes finds the optimum however many
        costed nodes there are. On other structures an exhaustive search
        finds it, which suits a handful of costed nodes.

        Parameters
        ----------
        costs : dict
            ``{node: what one copy uses}`` for the nodes that may be
            duplicated: a number (its cost) or, for several resources, a dict
            of resource → amount, naming the same resources for every node.
            Or, for a choice of component types, a list of
            [`ComponentOption`][repyability.ComponentOption] (each giving
            what one copy of it uses in the same way); the node's own model
            is then not used. Every copy is counted, including the original,
            so the cheapest allocation (one of each) uses the sum of the
            amounts. A number must be finite and positive; the amounts in a
            dict finite and non-negative.
        budget : float or dict, optional
            The limit on the one resource (a number), or on each resource a
            dict names (resources it leaves out are not limited). With no
            ``target``, reliability is maximised within it, and it must
            afford one of each costed node. With a ``target`` it adds limits
            to the minimisation.
        target : float, optional
            Minimise the total of one resource subject to system reliability
            >= target, in (0, 1).
        minimise : Hashable, optional
            The resource a ``target`` minimises. Needed only with several
            resources, none of them called ``"cost"`` (which is minimised by
            default).
        t : float, optional
            The mission time at which reliability is evaluated, a single
            number. Required for a time-varying RBD (or time-varying
            options); not needed when every node and option is a fixed
            probability.
        max_units : int or dict, optional
            The most copies allowed (at least 1) of every costed node (an
            int) or of particular costed nodes (a dict; nodes it leaves out
            are unlimited), counting copies of every type, e.g. for space
            limits. By default unlimited; the budget or target bounds the
            search, so every node (every option) must use some of a limited
            (or, with a target, the minimised) resource, or have a cap.
        required : int or dict, optional
            The number of a node's copies that must work (k-out-of-n), for
            every costed node (an int) or particular ones (a dict; others
            need 1). By default 1. Every design has at least this many
            copies.
        strategy : str or dict, optional
            How a node's copies are arranged, for every costed node (a
            string) or particular ones (a dict; others are active):
            ``"active"`` (the default): all copies operate, and the node
            works while ``required`` of them do; ``"cold"``: ``required``
            copies operate and the others wait unpowered as cold spares,
            switched in, in the order of the node's options, as operating
            copies fail (a [`StandbyModel`][repyability.StandbyModel]: exact
            for identical Exponential units, a numerical convolution for one
            unit required, and otherwise simulated from 10 000 lifetimes,
            seeded, so reproducible); ``"choose"``: whichever of
            the two is better, chosen for each node by the optimiser. Cold
            standby needs lifetime models, not fixed probabilities.
        switching_probability : float or dict, optional
            For cold standby, the probability that switching onto a spare
            succeeds, for every cold node (a number) or particular ones (a
            dict). By default 1.0 (perfect switching). A failed switch
            ends the arrangement. Imperfect switching is supported with one
            unit required.
        start_probability : float or dict, optional
            For cold standby, the probability that a spare starts once
            switched in, for every cold node (a number) or particular ones
            (a dict): a spare that fails to start is skipped, and the next
            one is tried, as a
            [`StandbyModel`][repyability.StandbyModel]'s
            ``start_probability`` (and a standby block's) means. By default
            1.0. Give it or ``switching_probability``, not both.
        mixing : bool, optional
            For nodes with options: whether their copies may be of
            different types (the default), or must all be of one type.
        method : str, optional
            ``"exact"`` (the default) returns a proven optimum, by dynamic
            programming for costed nodes in series with the rest (giving up
            with an explanatory error beyond 2,000,000 partial allocations)
            and otherwise by an exhaustive search (giving up beyond 500,000
            allocations examined, which is a handful of costed nodes).
            ``"greedy"`` repeatedly takes the step (one more copy, or a
            change of type) with the best log-reliability gain per unit of
            what it uses (its cost, the minimised resource with a target,
            or with several limits its total share of them): fast for any
            size, usually optimal or close, but not guaranteed optimal.

        Returns
        -------
        RedundancyAllocation
            The chosen ``units`` per costed node (copies of every type),
            with the resulting ``reliability``, the total ``cost`` (of the
            resource minimised, ``"cost"``, or the first resource), the
            total of every resource in ``resources``, the ``method`` used,
            each node's ``strategy`` and, for nodes with options, how many
            of each type in ``mix`` (see
            [`RedundancyAllocation`][repyability.RedundancyAllocation]).

        Raises
        ------
        ValueError
            If neither ``budget`` nor ``target`` is given, or on any other
            invalid input: an unknown ``method``; empty ``costs``; a costed
            node that is not a component node or is a repeated node; a cost
            that is not finite and positive (an amount in a dict, not finite
            and non-negative); nodes naming different resources, or a
            mixture of numbers and dicts; invalid options (an empty list,
            duplicate names, or a reliability that is not a model or a
            probability); a ``budget`` naming an unknown resource, or a
            number with several resources; a node nothing limits (see
            ``max_units``); an invalid ``max_units``, ``minimise``,
            ``mixing``, ``required`` (or one above ``max_units``),
            ``strategy``, ``switching_probability`` or
            ``start_probability`` (or both of the last two); cold standby of a
            fixed probability; ``t`` missing for a time-varying RBD or not a
            single number; a budget that cannot afford the required copies
            of each costed node; a ``target`` outside (0, 1) or not
            reachable (within ``max_units`` and the budget); or an exact
            search that is too large.
        NotImplementedError
            If a costed node is in a common-cause group whose model is an
            ``MGL`` or ``AlphaFactor`` (its parameters are for its group's
            size), or has options or cold spares (see above).

        References
        ----------
        D. E. Fyffe, W. W. Hines and N. K. Lee, "System reliability
        allocation and a computational algorithm", IEEE Transactions on
        Reliability, 17(2), 64-69, 1968.

        J. D. Kettelle, "Least-cost allocations of reliability investment",
        Operations Research, 10(2), 249-265, 1962 (dominance in a dynamic
        program over the subsystems of a series system).

        D. W. Coit and A. E. Smith, "Reliability optimization of
        series-parallel systems using a genetic algorithm", IEEE
        Transactions on Reliability, 45(2), 254-260, 1996 (component
        mixing).

        D. W. Coit and J. Liu, "System reliability optimization with
        k-out-of-n subsystems", International Journal of Reliability,
        Quality and Safety Engineering, 7(2), 129-142, 2000.

        D. W. Coit, "Cold-standby redundancy optimization for nonrepairable
        systems", IIE Transactions, 33(6), 471-478, 2001.

        D. W. Coit, "Maximization of system reliability with a choice of
        redundancy strategies", IIE Transactions, 35(6), 535-543, 2003.

        Examples
        --------
        Two components in series, 90% and 80% reliable, one cost unit each.
        With a budget of 3 the extra copy goes to the weaker component:

        >>> from surpyval import FixedEventProbability
        >>> from repyability import ComponentOption, NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": FixedEventProbability.from_params(0.1),
        ...         "b": FixedEventProbability.from_params(0.2),
        ...     },
        ... )
        >>> best = rbd.allocate_redundancy({"a": 1.0, "b": 1.0}, budget=3)
        >>> best.units
        {'a': 1, 'b': 2}
        >>> round(best.reliability, 4)
        0.864

        The cheapest design that is at least 90% reliable needs two of each:

        >>> rbd.allocate_redundancy({"a": 1.0, "b": 1.0}, target=0.9).units
        {'a': 2, 'b': 2}

        With weight limited as well as cost, a second ``a`` (3 kg) no longer
        fits, and the budget goes on more copies of ``b``:

        >>> costs = {
        ...     "a": {"cost": 1, "weight": 3},
        ...     "b": {"cost": 1, "weight": 1},
        ... }
        >>> best = rbd.allocate_redundancy(
        ...     costs, budget={"cost": 4, "weight": 6}
        ... )
        >>> best.units, round(best.reliability, 4), best.resources
        ({'a': 1, 'b': 3}, 0.8928, {'cost': 4.0, 'weight': 6.0})

        ``b`` may instead be built from a standard part (80%, cost 1) or a
        premium one (98%, cost 2). Within a budget of 5 the best design
        mixes them; with every copy of ``b`` of one type it is less
        reliable:

        >>> choice = [
        ...     ComponentOption("standard", 0.8, cost=1),
        ...     ComponentOption("premium", 0.98, cost=2),
        ... ]
        >>> best = rbd.allocate_redundancy({"a": 1, "b": choice}, budget=5)
        >>> best.units, best.mix, round(best.reliability, 5)
        ({'a': 2, 'b': 2}, {'b': {'standard': 1, 'premium': 1}}, 0.98604)
        >>> same = rbd.allocate_redundancy(
        ...     {"a": 1, "b": choice}, budget=5, mixing=False
        ... )
        >>> same.mix, round(same.reliability, 5)
        ({'b': {'standard': 3}}, 0.98208)

        A pump that must deliver with two units running (2-out-of-n), as
        active copies or with cold spares, whichever is better. At 1000
        hours cold spares are better:

        >>> import surpyval as surv
        >>> station = NonRepairableRBD(
        ...     [("s", "pumps"), ("pumps", "t")],
        ...     {"pumps": surv.Exponential.from_params([1 / 2000])},
        ... )
        >>> best = station.allocate_redundancy(
        ...     {"pumps": 1}, budget=4, t=1000, required=2, strategy="choose"
        ... )
        >>> best.units, best.strategy, round(best.reliability, 4)
        ({'pumps': 4}, {'pumps': 'cold'}, 0.9197)
        """
        if budget is None and target is None:
            raise ValueError("Give a budget, a target, or both.")
        problem = self._redundancy_problem(
            costs,
            budget,
            target,
            minimise,
            t,
            max_units,
            required,
            strategy,
            switching_probability,
            start_probability,
            mixing,
            method,
        )
        nodes, kinds, caps, limits = (
            problem.nodes,
            problem.kinds,
            problem.caps,
            problem.limits,
        )
        primary, fewest, ways = problem.primary, problem.fewest, problem.ways
        evaluate, within, menus = (
            problem.evaluate,
            problem.within,
            problem.menus,
        )
        greedy_strategies = problem.greedy_strategies
        found: Optional[tuple]
        if target is None:
            if method == "greedy":
                found = redundancy_allocation.greedy(
                    evaluate,
                    kinds,
                    caps,
                    budget=limits,
                    primary=primary,
                    mixing=mixing,
                    fewest=fewest,
                    strategies=greedy_strategies,
                )
                if not within(found[2]):
                    raise ValueError(
                        "The greedy search could not start within the "
                        "budget (one copy of each node, of its cheapest "
                        "option); use method='exact'."
                    )
            elif problem.in_series:
                found = self._series_redundancy(
                    nodes, menus(), limits, evaluate, primary
                )
            else:
                found = redundancy_allocation.exact_max_reliability(
                    evaluate, menus(), limits, primary
                )
            if found is None:
                raise ValueError(
                    "No allocation fits within the budget (one copy of each "
                    "node, of some option, does not fit)."
                )
        else:
            target = float(target)
            if not (0.0 < target < 1.0):
                raise ValueError(f"target must be in (0, 1), got {target!r}.")
            # The best reliability any allocation can reach: every costed node
            # at its cap of its most reliable kind (unlimited active copies of
            # a kind that can work reach 1; cold spares are taken to).
            ceiling = evaluate(
                tuple(
                    (
                        1.0
                        if "cold" in ways[i]
                        else 1.0
                        - min(
                            (
                                float(p == 0.0)
                                if caps[i] == math.inf
                                else active_unreliability(
                                    [1.0 - p], [caps[i]], fewest[i]
                                )
                            )
                            for p, _ in kinds[i]
                        )
                    )
                    for i in range(len(nodes))
                )
            )
            if ceiling < target:
                raise ValueError(
                    f"target {target:g} is unreachable: the best achievable "
                    f"system reliability is {ceiling:.6g}"
                    + (
                        " within max_units."
                        if max_units is not None
                        else " even with unlimited copies of the costed "
                        "nodes."
                    )
                )
            limited = any(math.isfinite(limit) for limit in limits)
            amounts, m = problem.amounts, problem.m
            start: Optional[tuple] = redundancy_allocation.greedy(
                evaluate,
                kinds,
                caps,
                budget=limits,
                target=target,
                primary=primary,
                mixing=mixing,
                fewest=fewest,
                strategies=greedy_strategies,
            )
            assert start is not None
            if start[0] < target or not within(start[2]):
                if method == "greedy" or not limited:
                    raise ValueError(
                        f"target {target:g} could not be reached: adding "
                        "copies stopped improving the system at reliability "
                        f"{start[0]:.6g}"
                        + (" within the budget." if limited else ".")
                    )
                start = None
                for i, node in enumerate(nodes):
                    if caps[i] == math.inf and not all(
                        any(
                            a[r] > 0.0 and math.isfinite(limits[r])
                            for r in range(m)
                        )
                        for a in amounts[i]
                    ):
                        raise ValueError(
                            f"The greedy search could not reach target "
                            f"{target:g} within the budget, and node {node!r} "
                            "is not limited by it; give it a max_units."
                        )
            if method == "greedy":
                found = start
            else:
                bound = None if start is None else start[1]
                if problem.in_series:
                    found = self._series_redundancy(
                        nodes,
                        menus(bound),
                        limits,
                        evaluate,
                        primary,
                        target=target,
                        bound=bound,
                    )
                else:
                    found = redundancy_allocation.exact_min_cost(
                        evaluate,
                        menus(bound),
                        target,
                        bound=math.inf if bound is None else bound,
                        budget=limits,
                        primary=primary,
                    )
                if found is None:
                    found = start
            if found is None:
                raise ValueError(
                    f"target {target:g} is unreachable within the budget."
                )

        return self._redundancy_result(problem, found, method)

    def _redundancy_problem(
        self,
        costs,
        budget,
        target,
        minimise,
        t,
        max_units,
        required,
        strategy,
        switching_probability,
        start_probability,
        mixing,
        method,
    ) -> SimpleNamespace:
        """Check the arguments of allocate_redundancy (and
        redundancy_front) and set up the problem the searches solve: the
        costed nodes, their kinds and designs, the limits and the exact
        system evaluation."""
        one_of("method", method, ("exact", "greedy"))
        if not isinstance(mixing, (bool, np.bool_)):
            raise ValueError(f"mixing must be True or False, got {mixing!r}.")
        mixing = bool(mixing)
        if not costs:
            raise ValueError("costs must name at least one node.")
        nodes = list(costs)
        for node in nodes:
            if node not in self.nodes:
                raise ValueError(
                    f"Node {node!r} in costs is not a component node of the "
                    "RBD (the input and output nodes cannot be duplicated)."
                )
            if node in self.repeated:
                raise ValueError(
                    f"Node {node!r} is a repeat of node "
                    f"{self.repeated[node]!r}; allocate redundancy to that "
                    "node instead."
                )
        options = self._redundancy_options(nodes, costs)
        labels, entries = [], []
        for node in nodes:
            if node in options:
                for option in options[node]:
                    labels.append(f"option {option.name!r} of node {node!r}")
                    entries.append(option.cost)
            else:
                labels.append(f"node {node!r}")
                entries.append(costs[node])
        resources, flat = self._redundancy_amounts(labels, entries)
        # What one copy of each kind uses, per node (one kind without
        # options).
        amounts = []
        for node in nodes:
            count = len(options.get(node, [None]))
            amounts.append(flat[:count])
            flat = flat[count:]
        limits = self._redundancy_limits(resources, budget)
        primary = self._redundancy_primary(resources, minimise, target)
        caps = redundancy_allocation.redundancy_caps(nodes, max_units)
        fewest = self._redundancy_required(nodes, required, caps)
        ways = self._redundancy_strategies(nodes, strategy)
        switching = self._redundancy_switching(
            nodes, switching_probability, ways, fewest
        )
        starts = self._redundancy_switching(
            nodes, start_probability, ways, fewest, "start_probability"
        )
        if any(p < 1.0 for p in switching) and any(p < 1.0 for p in starts):
            raise ValueError(
                "Give switching_probability (a failed switch ends the "
                "arrangement) or start_probability (a spare that fails to "
                "start is skipped, and the next one is tried), not both."
            )
        grouped = self._allocation_groups(nodes, options, ways)
        # The lifetime (or probability) model of one copy of each kind.
        models = [
            (
                [option.reliability for option in options[node]]
                if node in options
                else [self.reliabilities[node]]
            )
            for node in nodes
        ]
        for node, node_ways, node_models in zip(nodes, ways, models):
            if "cold" in node_ways and any(
                self._is_probability(model) or self._model_is_fixed(model)
                for model in node_models
            ):
                raise ValueError(
                    f"Cold standby needs lifetime models, but node {node!r} "
                    "(or one of its options) is a fixed probability."
                )
        m = len(resources)

        def limited_kind(amount) -> bool:
            return any(
                amount[r] > 0.0 and math.isfinite(limits[r]) for r in range(m)
            ) or (target is not None and amount[primary] > 0.0)

        for i, node in enumerate(nodes):
            if caps[i] == math.inf and not all(map(limited_kind, amounts[i])):
                raise ValueError(
                    f"Node {node!r} could be copied without limit: it uses "
                    "none of a limited resource. Give it a max_units, or "
                    "limit a resource it uses."
                )
        # The least one copy, and the required copies, of each node use of
        # each resource.
        cheapest = [
            [min(a[r] for a in node_amounts) for r in range(m)]
            for node_amounts in amounts
        ]
        least = [
            [n * amount for amount in row] for n, row in zip(fewest, cheapest)
        ]
        total_least = [math.fsum(row[r] for row in least) for r in range(m)]
        # Every limit given must afford one of each costed node.
        for r, limit in enumerate(limits):
            if isinstance(budget, dict):
                if resources[r] not in budget:
                    continue
            elif budget is None:
                continue
            need = total_least[r]
            if math.isfinite(limit) and (
                limit >= need - redundancy_allocation._slack(need)
            ):
                continue
            what = (
                "one of each"
                if max(fewest) == 1
                else "the required copies of each"
            )
            if isinstance(budget, dict):
                raise ValueError(
                    f"budget[{resources[r]!r}] must be finite and at least "
                    f"{need:g}, the {resources[r]} of {what} costed node; "
                    f"got {budget[resources[r]]!r}."
                )
            raise ValueError(
                f"budget must be finite and at least {need:g}, the cost of "
                f"{what} costed node; got {budget!r}."
            )
        if t is not None and np.ndim(t) != 0:
            raise ValueError("t must be a single mission time.")
        if t is None:
            varying = [
                f"option {option.name!r} of node {node!r}"
                for node, node_options in options.items()
                for option in node_options
                if not self._is_probability(option.reliability)
                and not self._model_is_fixed(option.reliability)
            ]
            if self.is_time_varying or varying:
                raise ValueError(
                    "t (the mission time) is required: "
                    + (
                        "this RBD is time-varying"
                        if self.is_time_varying
                        else f"{varying[0]} is time-varying"
                    )
                    + ", so its reliability depends on when it is evaluated."
                )
            # A fixed-probability RBD does not depend on time (as in sf()).
            t = 1.0
        x = np.atleast_1d(np.asarray(t, dtype=float))

        base = {
            node: np.asarray(p, dtype=float)
            for node, p in self._base_node_probabilities(
                x, set(), set()
            ).items()
        }
        # The groups' outcomes: under each, the nodes are independent.
        conditions = (
            list(self._ccf_conditions(base, set(), set()))
            if self.ccf_groups
            else None
        )
        # Each node's kinds: (reliability of one copy, what it uses). A
        # common-cause group member's copies join its group: under an
        # outcome in which no shock strikes it, each fails on its own, so a
        # copy's reliability is that of surviving its own causes.
        kinds = []
        for node, node_amounts in zip(nodes, amounts):
            if node in options:
                reliabilities = [
                    self._option_reliability(node, option, x)
                    for option in options[node]
                ]
            elif node in grouped:
                group = grouped[node]
                R = np.atleast_1d(base[group.members[0]])
                _, r_independent, _ = group.model._split(
                    group.members, 1.0 - R, R
                )
                reliabilities = [float(np.ravel(r_independent)[0])]
            else:
                reliabilities = [float(np.ravel(base[node])[0])]
            kinds.append(list(zip(reliabilities, node_amounts)))

        def cold(i: int) -> Callable[[tuple], float]:
            # The unreliability of a node's copies as cold standby (each
            # arrangement evaluated once).
            known: Dict[tuple, float] = {}

            def unreliability(counts: tuple) -> float:
                if sum(counts) == fewest[i]:
                    # No spares: the same as active copies (and exact).
                    return active(i)(counts)
                if counts not in known:
                    units = [
                        model
                        for model, n in zip(models[i], counts)
                        for _ in range(n)
                    ]
                    standby = StandbyModel(
                        units,
                        k=fewest[i],
                        switching_probability=switching[i],
                        start_probability=starts[i],
                    )
                    if standby.is_simulated:
                        raise NotImplementedError(
                            f"Node {nodes[i]!r}: cold standby of different "
                            f"units with {fewest[i]} operating has no exact "
                            "or numerical reliability, so its designs "
                            "cannot be scored: give its copies one model, "
                            "or need fewer of them working."
                        )
                    known[counts] = float(np.ravel(standby.ff(x))[0])
                return known[counts]

            return unreliability

        def active(i: int) -> Callable[[tuple], float]:
            # The unreliability of a node's copies as active redundancy.
            return functools.partial(
                redundancy_allocation.active_unreliability,
                [1.0 - p for p, _ in kinds[i]],
                fewest=fewest[i],
            )

        # Each node's strategies: name -> the unreliability of its copies.
        strategies = [
            {
                way: (active(i) if way == "active" else cold(i))
                for way in node_ways
            }
            for i, node_ways in enumerate(ways)
        ]
        cache: Dict[tuple, float] = {}

        def evaluate(reliabilities: tuple) -> float:
            if reliabilities not in cache:
                value: Union[float, np.ndarray]
                if conditions is None:
                    probabilities = dict(base)
                    for node, p in zip(nodes, reliabilities):
                        probabilities[node] = np.full_like(base[node], p)
                    value = self.system_probability(probabilities)
                else:
                    value = 0.0
                    for weight, given in conditions:
                        probabilities = dict(given)
                        for node, p in zip(nodes, reliabilities):
                            # A shock that strikes a member strikes its
                            # copies too.
                            if node in grouped and not np.any(given[node]):
                                continue
                            probabilities[node] = np.full_like(base[node], p)
                        value = value + weight * np.asarray(
                            self.system_probability(probabilities)
                        )
                cache[reliabilities] = float(np.ravel(value)[0])
            return cache[reliabilities]

        def within(designs) -> bool:
            # Whether an allocation fits the budget.
            used = self._redundancy_totals(
                amounts, [d.counts for d in designs], m
            )
            return all(
                used[r] <= limit + redundancy_allocation._slack(limit)
                for r, limit in enumerate(limits)
            )

        def menus(bound=None) -> list:
            # Each node's designs worth considering within the budget (and
            # the bound on the primary resource).
            found = []
            for i, node in enumerate(nodes):
                most, spare = caps[i], []
                for r in range(m):
                    limit = limits[r]
                    if r == primary and bound is not None:
                        limit = min(limit, bound)
                    limit += redundancy_allocation._slack(limit)
                    room = limit - (total_least[r] - least[i][r])
                    spare.append(room)
                    if math.isfinite(room) and cheapest[i][r] > 0.0:
                        most = min(most, math.floor(room / cheapest[i][r]))
                designs = []
                try:
                    for way, unreliability in strategies[i].items():
                        designs += redundancy_allocation.node_designs(
                            kinds[i],
                            most,
                            spare,
                            mixing,
                            primary,
                            fewest[i],
                            # Active copies: the built-in (and faster) form.
                            None if way == "active" else unreliability,
                            way,
                        )
                except ValueError as error:
                    raise ValueError(f"For node {node!r} {error}") from None
                designs = redundancy_allocation.best_designs(designs, primary)
                if not designs:
                    raise ValueError(
                        f"No design of node {node!r} fits within the budget."
                    )
                found.append(designs)
            return found

        # The greedy search's strategies (None: active copies only).
        greedy_strategies: List[Optional[Dict[str, Callable[[tuple], float]]]]
        greedy_strategies = [
            None if node_ways == ("active",) else strategies[i]
            for i, node_ways in enumerate(ways)
        ]
        # Whether every node is in series with the rest (alone a cut set),
        # and independent of it (in no common-cause group).
        in_series = False
        if method == "exact" and not grouped:
            cut_sets = self.get_min_cut_sets()
            in_series = all(frozenset([node]) in cut_sets for node in nodes)
        return SimpleNamespace(
            nodes=nodes,
            options=options,
            resources=resources,
            amounts=amounts,
            m=m,
            limits=limits,
            primary=primary,
            caps=caps,
            fewest=fewest,
            ways=ways,
            kinds=kinds,
            base=base,
            evaluate=evaluate,
            within=within,
            menus=menus,
            greedy_strategies=greedy_strategies,
            in_series=in_series,
        )

    @staticmethod
    def _redundancy_result(problem, found, method) -> RedundancyAllocation:
        """The RedundancyAllocation of a search result."""
        reliability, _, designs = found
        counts = [d.counts for d in designs]
        used = NonRepairableRBD._redundancy_totals(
            problem.amounts, counts, problem.m
        )
        totals = dict(zip(problem.resources, used))
        return RedundancyAllocation(
            units={
                node: int(sum(c)) for node, c in zip(problem.nodes, counts)
            },
            reliability=reliability,
            cost=totals[problem.resources[problem.primary]],
            method=method,
            resources=totals,
            mix={
                node: {
                    option.name: int(k)
                    for option, k in zip(problem.options[node], c)
                    if k
                }
                for node, c in zip(problem.nodes, counts)
                if node in problem.options
            },
            strategy={
                node: d.strategy for node, d in zip(problem.nodes, designs)
            },
        )

    @staticmethod
    def _redundancy_totals(amounts, counts, m) -> List[float]:
        """The total of each resource an allocation uses."""
        return [
            math.fsum(
                a[r] * k
                for kinds, c in zip(amounts, counts)
                for a, k in zip(kinds, c)
                if k
            )
            for r in range(m)
        ]

    @staticmethod
    def _redundancy_required(nodes, required, caps) -> list:
        """The number of copies of each costed node that must work."""
        if isinstance(required, dict):
            unknown = set(required) - set(nodes)
            if unknown:
                raise ValueError(
                    "required names node(s) not in costs: "
                    f"{sorted(map(str, unknown))}."
                )
            given = {node: required.get(node, 1) for node in nodes}
        else:
            given = {
                node: 1 if required is None else required for node in nodes
            }
        fewest = []
        for node, cap in zip(nodes, caps):
            k = given[node]
            if (
                isinstance(k, (bool, np.bool_))
                or not isinstance(k, (int, np.integer))
                or k < 1
            ):
                raise ValueError(
                    f"required for node {node!r} must be an integer of at "
                    f"least 1, got {k!r}."
                )
            if k > cap:
                raise ValueError(
                    f"max_units for node {node!r} is {cap}, fewer than the "
                    f"{k} copies it requires."
                )
            fewest.append(int(k))
        return fewest

    @staticmethod
    def _redundancy_strategies(nodes, strategy) -> list:
        """The redundancy strategies each costed node may use."""
        choices = {
            "active": ("active",),
            "cold": ("cold",),
            "choose": ("active", "cold"),
        }
        if isinstance(strategy, dict):
            unknown = set(strategy) - set(nodes)
            if unknown:
                raise ValueError(
                    "strategy names node(s) not in costs: "
                    f"{sorted(map(str, unknown))}."
                )
            given = {node: strategy.get(node, "active") for node in nodes}
        else:
            given = {node: strategy for node in nodes}
        for node in nodes:
            if given[node] not in choices:
                raise ValueError(
                    f"strategy for node {node!r} must be 'active', 'cold' or "
                    f"'choose', got {given[node]!r}."
                )
        return [choices[given[node]] for node in nodes]

    @staticmethod
    def _redundancy_switching(
        nodes,
        switching_probability,
        ways,
        fewest,
        name: str = "switching_probability",
    ):
        """The probability that switching onto each costed node's next cold
        spare succeeds (or, as ``name="start_probability"``, that each
        spare starts once switched in)."""
        cold = [node for node, way in zip(nodes, ways) if "cold" in way]
        if isinstance(switching_probability, dict):
            for node in switching_probability:
                if node not in cold:
                    raise ValueError(
                        f"{name} applies to cold standby, and "
                        f"node {node!r} is not a cold standby node in costs."
                    )
            given = {
                node: switching_probability.get(node, 1.0) for node in nodes
            }
        else:
            if float(switching_probability) != 1.0 and not cold:
                raise ValueError(
                    f"{name} applies to cold standby, which no "
                    "node uses (see strategy)."
                )
            given = {node: switching_probability for node in nodes}
        out = []
        for node, way, k in zip(nodes, ways, fewest):
            rho = float(given[node])
            if not 0.0 <= rho <= 1.0:
                raise ValueError(
                    f"{name} for node {node!r} must be in "
                    f"[0, 1], got {given[node]!r}."
                )
            if name == "switching_probability" and (
                rho < 1.0 and "cold" in way and k > 1
            ):
                raise ValueError(
                    "Imperfect switching is supported for cold standby with "
                    f"one unit required; node {node!r} requires {k}."
                )
            out.append(rho)
        return out

    @staticmethod
    def _redundancy_options(nodes, costs) -> dict:
        """The component options of the nodes given a list of them."""
        options = {}
        for node in nodes:
            entry = costs[node]
            if not isinstance(entry, (list, tuple)):
                continue
            if not entry:
                raise ValueError(
                    f"Node {node!r} has an empty list of options; give at "
                    "least one ComponentOption."
                )
            if not all(isinstance(o, ComponentOption) for o in entry):
                raise ValueError(
                    f"The options of node {node!r} must be ComponentOption "
                    "instances."
                )
            names = [o.name for o in entry]
            if len(set(names)) < len(names):
                raise ValueError(
                    f"The options of node {node!r} must have distinct "
                    f"names, got {names}."
                )
            for option in entry:
                value = option.reliability
                if NonRepairableRBD._is_probability(value):
                    if not 0.0 <= value <= 1.0:
                        raise ValueError(
                            f"The reliability of option {option.name!r} of "
                            f"node {node!r} must be in [0, 1], got {value!r}."
                        )
                elif not callable(getattr(value, "sf", None)):
                    raise ValueError(
                        f"The reliability of option {option.name!r} of node "
                        f"{node!r} must be a model with an sf method or a "
                        f"probability, got {value!r}."
                    )
            options[node] = list(entry)
        return options

    @staticmethod
    def _is_probability(value) -> bool:
        return isinstance(
            value, (int, float, np.integer, np.floating)
        ) and not isinstance(value, (bool, np.bool_))

    def _option_reliability(self, node, option, x) -> float:
        """The reliability of one copy of a component option at ``x``."""
        value = option.reliability
        if self._is_probability(value):
            return float(value)
        p = float(np.ravel(value.sf(x))[0])
        if not 0.0 <= p <= 1.0:
            raise ValueError(
                f"The reliability of option {option.name!r} of node "
                f"{node!r} must be in [0, 1], got {p!r}."
            )
        return p

    @staticmethod
    def _redundancy_amounts(labels, entries) -> tuple:
        """The resources, and what one copy uses of them for each entry of
        costs (a node, or one of its options)."""
        if all(isinstance(entry, dict) for entry in entries):
            resources = list(
                dict.fromkeys(r for entry in entries for r in entry)
            )
            if not resources:
                raise ValueError("costs must name at least one resource.")
            amounts = []
            for label, entry in zip(labels, entries):
                missing = [r for r in resources if r not in entry]
                if missing:
                    raise ValueError(
                        f"No amount of {missing} is given for {label}; "
                        "every node in costs must name the same resources."
                    )
                vector = []
                for r in resources:
                    amount = float(entry[r])
                    if not np.isfinite(amount) or amount < 0.0:
                        raise ValueError(
                            f"The {r} of {label} must be finite and "
                            f"non-negative, got {entry[r]!r}."
                        )
                    vector.append(amount)
                amounts.append(tuple(vector))
            return resources, amounts
        if any(isinstance(entry, dict) for entry in entries):
            raise ValueError(
                "costs must give every node (and option) a number (one "
                "resource) or every one a dict of resources, not a mixture."
            )
        amounts = []
        for label, entry in zip(labels, entries):
            cost = float(entry)
            if not np.isfinite(cost) or cost <= 0.0:
                raise ValueError(
                    f"The cost of {label} must be finite and positive, "
                    f"got {entry!r}."
                )
            amounts.append((cost,))
        return ["cost"], amounts

    @staticmethod
    def _redundancy_limits(resources, budget) -> tuple:
        """One limit per resource (inf where it is not limited)."""
        if budget is None:
            return (math.inf,) * len(resources)
        if isinstance(budget, dict):
            if not budget:
                raise ValueError("budget must limit at least one resource.")
            unknown = [r for r in budget if r not in resources]
            if unknown:
                raise ValueError(
                    f"budget names resource(s) {unknown} that costs does "
                    f"not use; the resources are {resources}."
                )
            return tuple(
                float(budget[r]) if r in budget else math.inf
                for r in resources
            )
        if len(resources) > 1:
            raise ValueError(
                "With several resources, budget must be a dict of limits, "
                f"e.g. {{{resources[0]!r}: ..., {resources[1]!r}: ...}}."
            )
        return (float(budget),)

    @staticmethod
    def _redundancy_primary(resources, minimise, target) -> int:
        """The index of the resource a target minimises (and that breaks
        ties): ``minimise``, else "cost", else the only (or first) one."""
        if minimise is not None:
            if target is None:
                raise ValueError(
                    "minimise names the resource a target minimises; give a "
                    "target too."
                )
            if minimise not in resources:
                raise ValueError(
                    f"minimise must name one of the resources {resources}, "
                    f"got {minimise!r}."
                )
            return resources.index(minimise)
        if "cost" in resources:
            return resources.index("cost")
        if len(resources) > 1 and target is not None:
            raise ValueError(
                "With several resources and none called 'cost', minimise "
                f"must name the one to minimise, from {resources}."
            )
        return 0

    def _series_redundancy(
        self,
        nodes,
        menus,
        limits,
        evaluate,
        primary,
        target=None,
        bound=None,
    ):
        """The exact optimum when every costed node is in series with the
        rest of the system, by the dynamic program of
        ``redundancy_allocation.series_front`` over each node's designs."""
        front = redundancy_allocation.series_front(
            self._design_choices(menus),
            budget=limits,
            bound=bound,
            primary=primary,
        )
        if not front:
            return None

        def chosen(picks):
            designs = tuple(menu[j] for menu, j in zip(menus, picks))
            return tuple(d.reliability for d in designs), designs

        if target is None:
            best = max(value for _, value, _ in front)
            ties = [f for f in front if f[1] >= best - 1e-12]
            use, _, picks = min(ties, key=lambda f: (f[0][primary], -f[1]))
            reliabilities, designs = chosen(picks)
            return evaluate(reliabilities), use[primary], designs
        # The system is the costed nodes times the rest, with the costed
        # nodes perfect.
        scale = evaluate(tuple(1.0 for _ in nodes))
        for use, value, picks in front:
            if scale * math.exp(value) < target * (1.0 - 1e-9):
                continue
            reliabilities, designs = chosen(picks)
            reliability = evaluate(reliabilities)
            if reliability >= target:
                return reliability, use[primary], designs
        return None

    @staticmethod
    def _design_choices(menus) -> list:
        """Each node's designs as (use, log-reliability) alternatives for
        the dynamic program."""
        return [
            [
                (
                    d.use,
                    (
                        math.log1p(-d.unreliability)
                        if d.unreliability < 1.0
                        else -math.inf
                    ),
                )
                for d in menu
            ]
            for menu in menus
        ]

    def redundancy_front(
        self,
        costs: Dict[
            Hashable,
            Union[float, Dict[Hashable, float], Sequence[ComponentOption]],
        ],
        *,
        budget: Union[float, Dict[Hashable, float], None] = None,
        t: Optional[float] = None,
        max_units: Union[int, Dict[Hashable, int], None] = None,
        required: Union[int, Dict[Hashable, int], None] = None,
        strategy: Union[str, Dict[Hashable, str]] = "active",
        switching_probability: Union[float, Dict[Hashable, float]] = 1.0,
        start_probability: Union[float, Dict[Hashable, float]] = 1.0,
        mixing: bool = True,
    ) -> List[RedundancyAllocation]:
        """The whole cost-reliability trade-off of redundancy allocation.

        Where ``allocate_redundancy`` returns the one best design for a
        budget or a target, this returns every design that no other beats
        by using no more of every resource while being at least as reliable
        (the Pareto front of multi-objective redundancy allocation, e.g.
        Taboada et al., 2007). With one resource
        it is the best reliability for each level of spending, so a design
        can be chosen by looking at the whole curve; the best design within
        any budget, and the cheapest meeting any target, are on it. With
        several resources it is the best reliability for each combination
        of them.

        The front is exact: when every costed node is in series with the
        rest of the system it comes from the dynamic program behind
        ``allocate_redundancy``, and otherwise from evaluating every
        combination of node designs within the budget (giving up with an
        explanatory error beyond 500,000 of them).

        Parameters
        ----------
        costs : dict
            What one copy of each costed node uses, as for
            ``allocate_redundancy``: a number, a dict of resources, or a
            list of [`ComponentOption`][repyability.ComponentOption].
        budget : float or dict, optional
            Limits on the resources, as for ``allocate_redundancy``. The
            budget or ``max_units`` must bound every node's copies.
        t : float, optional
            The mission time, as for ``allocate_redundancy``.
        max_units : int or dict, optional
            The most copies of each node, as for ``allocate_redundancy``.
        required : int or dict, optional
            The copies of each node that must work, as for
            ``allocate_redundancy``.
        strategy : str or dict, optional
            ``"active"``, ``"cold"`` or ``"choose"``, as for
            ``allocate_redundancy``.
        switching_probability : float or dict, optional
            For cold standby, as for ``allocate_redundancy``.
        start_probability : float or dict, optional
            For cold standby, as for ``allocate_redundancy``.
        mixing : bool, optional
            Whether a node's copies may mix types, as for
            ``allocate_redundancy``.

        Returns
        -------
        list of RedundancyAllocation
            One per non-dominated design, by increasing ``cost`` (the total
            of ``"cost"``, or of the first resource), the most reliable
            first among equals. With one resource the reliability rises
            along the list.

        Raises
        ------
        ValueError
            On invalid input, as for ``allocate_redundancy``, if a node's
            copies are not bounded by the budget or ``max_units``, or if
            there are too many designs to evaluate.
        NotImplementedError
            As for ``allocate_redundancy``.

        References
        ----------
        H. A. Taboada, F. Baheranwala, D. W. Coit and N. Wattanapongsakorn,
        "Practical solutions for multi-objective optimization: an
        application to system reliability design problems", Reliability
        Engineering & System Safety, 92(3), 314-322, 2007.

        Examples
        --------
        Two components in series, 90% and 80% reliable, one cost unit each,
        spending up to 5:

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": FixedEventProbability.from_params(0.1),
        ...         "b": FixedEventProbability.from_params(0.2),
        ...     },
        ... )
        >>> front = rbd.redundancy_front({"a": 1.0, "b": 1.0}, budget=5)
        >>> for design in front:
        ...     print(design.cost, design.units, round(design.reliability, 4))
        2.0 {'a': 1, 'b': 1} 0.72
        3.0 {'a': 1, 'b': 2} 0.864
        4.0 {'a': 2, 'b': 2} 0.9504
        5.0 {'a': 2, 'b': 3} 0.9821
        """
        problem = self._redundancy_problem(
            costs,
            budget,
            None,
            None,
            t,
            max_units,
            required,
            strategy,
            switching_probability,
            start_probability,
            mixing,
            "exact",
        )
        menus = problem.menus()
        if problem.in_series:
            found = []
            for use, _, picks in redundancy_allocation.series_front(
                self._design_choices(menus),
                budget=problem.limits,
                primary=problem.primary,
            ):
                designs = tuple(menu[j] for menu, j in zip(menus, picks))
                reliability = problem.evaluate(
                    tuple(d.reliability for d in designs)
                )
                found.append((use, reliability, designs))
            # The same front, ordered by the exact system reliabilities.
            front = redundancy_allocation._sorted_front(found, problem.primary)
        else:
            front = redundancy_allocation.exact_front(
                problem.evaluate, menus, problem.limits, problem.primary
            )
        return [
            self._redundancy_result(problem, allocation, "exact")
            for allocation in front
        ]

    def allocate_reliability_redundancy(
        self,
        uses: Dict[
            Hashable,
            Callable[[float, int], Union[float, Dict[Hashable, float]]],
        ],
        *,
        budget: Union[float, Dict[Hashable, float]],
        bounds: Union[
            Tuple[float, float], Dict[Hashable, Tuple[float, float]]
        ],
        t: Optional[float] = None,
        max_units: Union[int, Dict[Hashable, int], None] = None,
    ) -> ReliabilityRedundancyAllocation:
        """Choose each node's component reliability and number of copies
        together: the reliability-redundancy allocation problem (RRAP).

        Joins reliability allocation (what each component must achieve) to
        redundancy allocation (how many copies to fit): for each node in
        ``uses``, pick a component reliability ``r`` within its ``bounds``
        and a number of active copies ``n``, giving the node reliability
        ``1 - (1 - r) ** n``, to maximise system reliability within the
        budget. What the copies use is a function of both, typically rising
        steeply as ``r`` approaches 1 (Tillman, Hwang & Kuo, 1977). The
        node's own model in the RBD is not used; the other nodes stay as
        they are, evaluated at the mission time ``t``. Any structure works:
        the system reliability and its gradient come from the exact engine.

        It is solved exactly over the copies by branch and bound: each copy
        vector that fits the budget at the lowest reliabilities is bounded
        above by the system reliability with every node at the highest
        reliability it could afford alone, and the vectors are solved in
        decreasing order of that bound -- each a continuous problem for the
        reliabilities, solved by SLSQP with the exact gradient, from the
        lowest reliabilities and from the most that the budget has for
        every node alike -- until no bound beats the best found. The
        continuous problem is solved to a local optimum, which for a series
        system with costs convex in the reliabilities is the global one. On
        the classic benchmarks (series, series-parallel, bridge and
        overspeed protection systems) it returns the best published
        solutions.

        Parameters
        ----------
        uses : dict
            ``{node: function}``: ``function(r, n)`` gives what ``n`` copies
            of component reliability ``r`` use, a number (their cost) or a
            dict of resource -> amount, naming the same resources for every
            node. It must not decrease as ``r`` or ``n`` grows.
        budget : float or dict
            The limit on the one resource (a number), or on each resource a
            dict names (resources it leaves out are not limited).
        bounds : tuple or dict
            The lowest and highest component reliability, ``(low, high)``
            in [0, 1], for every node (a tuple) or for each node (a dict
            naming every node in ``uses``). The lowest must be affordable.
        t : float, optional
            The mission time at which the other nodes' reliabilities are
            evaluated. Required for a time-varying RBD.
        max_units : int or dict, optional
            The most copies of every node (an int) or of particular nodes
            (a dict). By default the budget bounds them.

        Returns
        -------
        ReliabilityRedundancyAllocation
            The ``units`` and ``component_reliability`` of each node, the
            system ``reliability``, and the total of each resource used
            (``resources``; ``cost`` is the total of ``"cost"``, or of the
            first resource).

        Raises
        ------
        ValueError
            On invalid input: empty ``uses``, a node that is not a component
            node or is a repeated node, a use that is not a function or
            returns something other than finite, non-negative amounts of the
            same resources for every node, a ``budget`` naming an unknown
            resource, invalid ``bounds`` or ``max_units``, ``t`` missing for
            a time-varying RBD, a budget that cannot afford one copy of each
            node at its lowest reliability, a node whose copies nothing
            bounds, or more than 500,000 copy vectors to consider.
        NotImplementedError
            If a node in ``uses`` is in a common-cause group: its component
            reliability is the group's.

        References
        ----------
        F. A. Tillman, C.-L. Hwang and W. Kuo, "Determining component
        reliability and redundancy for optimum system reliability", IEEE
        Transactions on Reliability, 26(3), 162-165, 1977.

        Examples
        --------
        Two components in series. A component's reliability ``r`` is
        chosen in [0.5, 0.999]; each copy costs 10 to fit, plus
        ``(-1 / log(r)) ** 1.5``, which rises steeply as ``r`` nears 1.
        Within a budget of 100, three copies of each at ``r = 0.754`` is
        best:

        >>> import math
        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": FixedEventProbability.from_params(0.1),
        ...         "b": FixedEventProbability.from_params(0.2),
        ...     },
        ... )
        >>> def cost(r, n):
        ...     return n * (10 + (-1 / math.log(r)) ** 1.5)
        >>> best = rbd.allocate_reliability_redundancy(
        ...     {"a": cost, "b": cost}, budget=100, bounds=(0.5, 0.999)
        ... )
        >>> best.units
        {'a': 3, 'b': 3}
        >>> [round(r, 3) for r in best.component_reliability.values()]
        [0.754, 0.754]
        >>> round(best.reliability, 4)
        0.9705
        """
        if not uses:
            raise ValueError("uses must name at least one node.")
        nodes = list(uses)
        for node in nodes:
            if node not in self.nodes:
                raise ValueError(
                    f"Node {node!r} in uses is not a component node of the "
                    "RBD (the input and output nodes cannot be duplicated)."
                )
            if node in self.repeated:
                raise ValueError(
                    f"Node {node!r} is a repeat of node "
                    f"{self.repeated[node]!r}; allocate to that node instead."
                )
            if not callable(uses[node]):
                raise ValueError(
                    f"uses[{node!r}] must be a function of (r, n), got "
                    f"{uses[node]!r}."
                )
        self._require_free_of_groups(nodes)
        if isinstance(bounds, dict):
            missing = [node for node in nodes if node not in bounds]
            unknown = [node for node in bounds if node not in uses]
            if missing or unknown:
                raise ValueError(
                    "bounds must give (low, high) for exactly the nodes in "
                    f"uses; missing {missing}, unknown {unknown}."
                )
            ranges = [bounds[node] for node in nodes]
        else:
            ranges = [bounds] * len(nodes)
        limits_of = []
        for node, pair in zip(nodes, ranges):
            try:
                low, high = (float(value) for value in pair)
            except (TypeError, ValueError):
                raise ValueError(
                    f"The bounds of node {node!r} must be a pair (low, "
                    f"high), got {pair!r}."
                ) from None
            if not 0.0 <= low <= high <= 1.0:
                raise ValueError(
                    f"The bounds of node {node!r} must satisfy 0 <= low <= "
                    f"high <= 1, got {pair!r}."
                )
            limits_of.append((low, high))
        # The resources, from what one copy of each node uses at its lowest
        # reliability.
        labels = [f"node {node!r}" for node in nodes]
        entries = [
            uses[node](low, 1) for node, (low, _) in zip(nodes, limits_of)
        ]
        if all(isinstance(entry, dict) for entry in entries):
            resources, _ = self._redundancy_amounts(labels, entries)
        else:
            resources = ["cost"]
            for label, entry in zip(labels, entries):
                if isinstance(entry, dict) or not np.isfinite(float(entry)):
                    raise ValueError(
                        f"The use of {label} must be a finite number or a "
                        f"dict of resources for every node, got {entry!r}."
                    )
        m = len(resources)

        def vector(node):
            # The node's use as a tuple, one amount per resource.
            function = uses[node]

            def use(r: float, n: int) -> Tuple[float, ...]:
                amount = function(r, n)
                if isinstance(amount, dict):
                    values = tuple(float(amount[x]) for x in resources)
                else:
                    values = (float(amount),)
                if len(values) != m or not all(
                    np.isfinite(v) and v >= 0.0 for v in values
                ):
                    raise ValueError(
                        f"The use of node {node!r} at r={r!r}, n={n!r} must "
                        "be finite and non-negative amounts of the resources "
                        f"{resources}, got {amount!r}."
                    )
                return values

            return use

        use_vectors = [vector(node) for node in nodes]
        limits = self._redundancy_limits(resources, budget)
        caps = redundancy_allocation.redundancy_caps(nodes, max_units)
        for i, node in enumerate(nodes):
            if caps[i] == math.inf:
                # Unbounded unless a limited resource grows with the copies.
                others = [
                    math.fsum(
                        use_vectors[j](limits_of[j][0], 1)[r]
                        for j in range(len(nodes))
                        if j != i
                    )
                    for r in range(m)
                ]
                n = 1
                while all(
                    others[r] + amount <= limits[r]
                    for r, amount in enumerate(
                        use_vectors[i](limits_of[i][0], n)
                    )
                ):
                    n += 1
                    if n > 10_000:
                        raise ValueError(
                            f"Node {node!r} could be copied without limit: "
                            "its copies do not use enough of a limited "
                            "resource. Give it a max_units."
                        )
        if t is not None and np.ndim(t) != 0:
            raise ValueError("t must be a single mission time.")
        if t is None:
            if self.is_time_varying:
                raise ValueError(
                    "t (the mission time) is required: this RBD is "
                    "time-varying, so its reliability depends on when it is "
                    "evaluated."
                )
            t = 1.0
        x = np.atleast_1d(np.asarray(t, dtype=float))
        structure = self._decomposition()

        def first(chances) -> Dict[Any, float]:
            return {n: float(np.ravel(v)[0]) for n, v in chances.items()}

        # The nodes' chances of working and of failing, under each of the
        # groups' outcomes (one, with no groups): the costed nodes are in
        # none, so independent of them.
        conditions = [
            (float(np.ravel(weight)[0]), first(works), first(fails))
            for weight, works, fails in self._ccf_outcomes(
                *self._importance_inputs(x, (), ()), (), ()
            )
        ]

        def system(reliabilities, unreliabilities):
            works, fails, gradient = 0.0, 0.0, np.zeros(len(nodes))
            for weight, p, q in conditions:
                R, Q, slopes = structure.value_and_gradient(
                    {**p, **dict(zip(nodes, reliabilities))},
                    {**q, **dict(zip(nodes, unreliabilities))},
                )
                works += weight * R
                fails += weight * Q
                gradient += weight * np.array(
                    [slopes.get(node, 0.0) for node in nodes]
                )
            return works, fails, tuple(gradient)

        reliability, units, components = (
            redundancy_allocation.reliability_redundancy(
                system, use_vectors, limits, limits_of, caps
            )
        )
        amounts = [
            use_vectors[i](components[i], units[i]) for i in range(len(nodes))
        ]
        totals = {
            resource: math.fsum(a[r] for a in amounts)
            for r, resource in enumerate(resources)
        }
        primary = resources.index("cost") if "cost" in resources else 0
        return ReliabilityRedundancyAllocation(
            units=dict(zip(nodes, map(int, units))),
            component_reliability=dict(zip(nodes, components)),
            reliability=reliability,
            cost=totals[resources[primary]],
            resources=totals,
        )

    def unreliability(self, x: Optional[ArrayLike] = None, *args, **kwargs):
        """System unreliability at time/s ``x``; the same as ``ff``.

        ``1 - sf(x)``, the probability that the system has failed by ``x``,
        worked out in its own right, so that a small one keeps its
        precision (see [`ff`][repyability.NonRepairableRBD.ff]).

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        *args
            Further positional arguments of ``ff`` (``working_nodes``,
            ``broken_nodes``, ``method``).
        **kwargs
            Keyword arguments of ``ff``.

        Returns
        -------
        float or numpy.ndarray
            The system unreliability: a float for scalar ``x``, an array for
            array ``x``.

        Raises
        ------
        ValueError
            As for ``sf``.
        NotImplementedError
            As for ``sf``.
        """
        return self.ff(x, *args, **kwargs)

    def reliability(self, x: Optional[ArrayLike] = None, *args, **kwargs):
        """System reliability at time/s ``x``; the same as ``sf``.

        The probability that the system is still working at ``x`` (see
        [`sf`][repyability.NonRepairableRBD.sf]).

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        *args
            Further positional arguments of ``sf`` (``working_nodes``,
            ``broken_nodes``, ``method``).
        **kwargs
            Keyword arguments of ``sf``.

        Returns
        -------
        float or numpy.ndarray
            The system reliability: a float for scalar ``x``, an array for
            array ``x``.

        Raises
        ------
        ValueError
            As for ``sf``.
        NotImplementedError
            As for ``sf``.
        """
        return self.sf(x, *args, **kwargs)

    def cs(self, x: ArrayLike, X: ArrayLike, *args, **kwargs) -> np.ndarray:
        """Conditional survival of the system.

        The probability that the system survives a *further* ``x`` given it
        has survived to age ``X``: ``R(x | X) = sf(X + x) / sf(X)``. The
        whole system is conditioned on having survived, not each component
        on its own age; for per-component ages use
        [`sf_given_state`][repyability.NonRepairableRBD.sf_given_state].

        The result is clipped to [0, 1] and is 0 where ``sf(X)`` is 0.
        ``x`` and ``X`` broadcast against each other.

        Parameters
        ----------
        x : array_like
            The further duration/s at which conditional survival is evaluated.
        X : array_like
            The age/s the system is known to have survived to.
        *args
            Further positional arguments of ``sf`` (``working_nodes``,
            ``broken_nodes``, ``method``).
        **kwargs
            Keyword arguments of ``sf``.

        Returns
        -------
        float or numpy.ndarray
            The conditional survival probability: a float if both ``x`` and
            ``X`` are scalars, otherwise an array.

        Raises
        ------
        ValueError
            As for ``sf``.
        NotImplementedError
            As for ``sf``.

        Examples
        --------
        A component 50 hours old survives the next 10 hours with a higher
        probability than it had of surviving from new to 60 hours:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(rbd.cs(10, 50), 4)
        0.8958
        >>> round(rbd.sf(60), 4)
        0.6977
        """
        return conditional_survival(self, x, X, *args, **kwargs)

    @check_x
    @check_x
    def Hf(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> np.ndarray:
        """System cumulative hazard ``H(x) = -ln R(x)`` at time/s ``x``.

        Exact given the exact system reliability ``R(x)`` from
        [`sf`][repyability.NonRepairableRBD.sf] (so it honours
        common-cause groups); +inf wherever the system reliability has
        reached zero. While the system is more likely to work than not, it
        is ``-log1p(-F(x))``, from the unreliability ``F`` of
        [`ff`][repyability.NonRepairableRBD.ff], so that a small one keeps
        its precision.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working, by default none (as for ``sf``).
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed, by default none (as for ``sf``).
        method : str, optional
            ``"p"`` or ``"c"``, as for ``sf``.

        Returns
        -------
        float or numpy.ndarray
            The cumulative hazard: a float for scalar ``x``, an array for
            array ``x``.

        Raises
        ------
        ValueError
            As for ``sf``.
        NotImplementedError
            As for ``sf``.

        Examples
        --------
        For a single exponential component ``H(x)`` is the failure rate
        times ``x``:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> round(rbd.Hf(50), 6)
        0.5
        """
        return cumulative_hazard(
            *self._sf_and_ff(x, working_nodes, broken_nodes, method)
        )

    @check_x
    def df(
        self,
        x: Optional[ArrayLike] = None,
        dx: float = 1e-6,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ) -> np.ndarray:
        """System failure density ``f(x) = -dR/dx`` at time/s ``x``.

        Computed by a central finite difference of the system reliability
        from [`sf`][repyability.NonRepairableRBD.sf] (so it honours
        common-cause groups), with step ``h = dx * |x|``, relative to
        ``x`` (at 0, ``dx`` of the shortest of the nodes' typical failure
        times), so that it does not depend on the unit of time. While the
        system is more likely to work than not, the difference is taken of its
        unreliability from [`ff`][repyability.NonRepairableRBD.ff]
        instead, which keeps its precision where the reliability's change
        would be lost to rounding. The lower point is clipped at 0, so the
        step never crosses into negative time (the difference is one-sided
        near 0), and negative results (numerical noise) are clipped to 0.
        It assumes ``R`` is smooth near ``x``, which does not hold where a
        node model's reliability has a kink or a step.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD (whose density is 0).
        dx : float, optional
            Relative finite-difference step, by default 1e-6.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working, by default none (as for ``sf``).
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed, by default none (as for ``sf``).
        method : str, optional
            ``"p"`` or ``"c"``, as for ``sf``.

        Returns
        -------
        float or numpy.ndarray
            The failure density: a float for scalar ``x``, an array for
            array ``x``.

        Raises
        ------
        ValueError
            As for ``sf``.
        NotImplementedError
            As for ``sf``.

        Examples
        --------
        For a single exponential component ``f(x) = rate * exp(-rate * x)``:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> round(rbd.df(50), 6)
        0.006065
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return density_by_differences(
            lambda t: self._sf_and_ff(t, working_nodes, broken_nodes, method),
            x,
            difference_steps(x, dx, self._time_scale),
        )

    @check_x
    def hf(
        self, x: Optional[ArrayLike] = None, dx: float = 1e-6, **kwargs
    ) -> np.ndarray:
        """System hazard rate ``h(x) = f(x) / R(x)`` at time/s ``x``.

        The numerical failure density from
        [`df`][repyability.NonRepairableRBD.df] over the exact system
        reliability from [`sf`][repyability.NonRepairableRBD.sf] (both
        honour common-cause groups). It is +inf wherever the system
        reliability has reached zero.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        dx : float, optional
            Relative finite-difference step passed to ``df``, by default
            1e-6.
        **kwargs
            Keyword arguments of ``sf`` (``working_nodes``,
            ``broken_nodes``, ``method``).

        Returns
        -------
        float or numpy.ndarray
            The hazard rate: a float for scalar ``x``, an array for array
            ``x``.

        Raises
        ------
        ValueError
            As for ``sf``.
        NotImplementedError
            As for ``sf``.

        Examples
        --------
        A single exponential component has a constant hazard rate:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> round(rbd.hf(50), 6)
        0.01
        """
        sf = np.asarray(self.sf(x, **kwargs), dtype=float)
        density = self.df(x, dx=dx, **kwargs)
        return np.divide(
            density,
            sf,
            out=np.full_like(density, np.inf),
            where=sf > 0,
        )

    @check_x
    def node_sf(
        self, x: Optional[ArrayLike] = None, *args, **kwargs
    ) -> Dict[Any, Union[float, np.ndarray]]:
        """Reliability of each node at time/s ``x``.

        Each node model's own ``sf(x)``, including the input and output
        nodes (always 1). A repeated node appears only under the node it
        repeats.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        *args
            Accepted but ignored, so ``working_nodes``/``broken_nodes`` do
            not apply here.
        **kwargs
            Accepted but ignored.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: reliability}``: floats for scalar ``x``, arrays for
            array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> {k: round(v, 4) for k, v in sorted(rbd.node_sf(50).items())}
        {'c': 0.7788, 's': 1.0, 't': 1.0}
        """
        node_sf: Dict[Any, Union[float, np.ndarray]] = {}
        for node_name, node in self.reliabilities.items():
            node_sf[node_name] = node.sf(x)
        return node_sf

    @check_x
    def node_ff(
        self, x: Optional[ArrayLike] = None, *args, **kwargs
    ) -> Dict[Any, Union[float, np.ndarray]]:
        """Unreliability of each node at time/s ``x``.

        Each node model's own ``ff(x)``, including the input and output
        nodes (always 0). A repeated node appears only under the node it
        repeats.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        *args
            Accepted but ignored, so ``working_nodes``/``broken_nodes`` do
            not apply here.
        **kwargs
            Accepted but ignored.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: unreliability}``: floats for scalar ``x``, arrays for
            array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD.
        """
        node_ff: Dict[Any, Union[float, np.ndarray]] = {}
        for node_name, node in self.reliabilities.items():
            node_ff[node_name] = node.ff(x)

        return node_ff

    @property
    def is_fixed(self) -> bool:
        """Whether the system reliability is constant in time.

        True when every node is a fixed (per-demand) probability, such as a
        ``surpyval.FixedEventProbability``, a
        [`RepeatedNode`][repyability.RepeatedNode] of one, or a nested
        fixed-probability RBD; perfect nodes do not count either way. Any
        other model (a lifetime distribution, a standby or load-sharing
        node, ...) makes the RBD time-varying.

        For a fixed-probability RBD the time argument ``x`` of the
        reliability and importance methods may be omitted, and the
        methods that solve for a time (``time_to_reliability``,
        ``bx_life``, ``remaining_life``) raise a ValueError. Decided when
        the RBD is built.
        """
        return self._fixed_probs

    @staticmethod
    def _model_is_fixed(model) -> bool:
        """Whether a node model's reliability does not vary with time."""
        if isinstance(model, NonRepairableRBD):
            return model.is_fixed
        if model is PerfectReliability or model is PerfectUnreliability:
            return True
        if isinstance(model, (StandbyModel, LoadSharingModel)):
            return False
        if isinstance(model, RepeatedNode):
            return is_fixed_probability(model.model)
        return is_fixed_probability(model)

    @property
    def is_time_varying(self) -> bool:
        """Whether the system reliability varies with time.

        The complement of
        [`is_fixed`][repyability.NonRepairableRBD.is_fixed]: True when at
        least one node's reliability depends on time, in which case the
        time argument ``x`` must be given.
        """
        return not self._fixed_probs

    def _node_is_analytic(self, model) -> bool:
        """Whether a node's reliability is computed without simulation:
        exactly or numerically (see ``repyability.rbd.routes``)."""

        return model_route(model)[0] in (EXACT, NUMERICAL)

    def get_non_analytic_nodes(self) -> dict[Any, str]:
        """The nodes with no exact or numerical reliability.

        Such a node is a [`StandbyModel`][repyability.StandbyModel] or
        [`LoadSharingModel`][repyability.LoadSharingModel] with no closed
        form or numerical method (see their ``is_simulated``), or a repeated
        node or nested RBD of one: only the simulations take it, and the
        analyses that need its reliability refuse. ``analysis_routes`` says
        how each analysis of the RBD is computed.

        Returns
        -------
        dict[Any, str]
            ``{node: type name of its model}`` for every such node, e.g.
            ``{"a": "StandbyModel"}``. Empty if there is none.
        """
        non_analytic: dict[Any, str] = {}
        for node_name, model in self.reliabilities.items():
            if not self._node_is_analytic(model):
                non_analytic[node_name] = type(model).__name__
        return non_analytic

    def is_analytically_solvable(self) -> bool:
        """Whether every node has an exact or numerical reliability.

        The exact system reliability (``sf`` and the methods built on it)
        is worked out from each node's own ``sf(t)``: a closed form for
        surpyval distributions, for
        [`RegressionNode`][repyability.RegressionNode] and the perfect
        nodes, and a closed form or a numerical method for most standby
        and load-sharing arrangements. The rest have none (see
        ``get_non_analytic_nodes``), which makes this False: the analyses
        that need their reliability refuse, and the simulations take them.
        ``analysis_routes`` says how each analysis is computed.

        The result is also stored at construction in
        ``structure_check["is_analytically_solvable"]``.

        Returns
        -------
        bool
            True if no node's reliability is simulated; False otherwise
            (``get_non_analytic_nodes`` lists which).

        Examples
        --------
        One cold spare for one unit is a numerical convolution; two units
        of three needed working, with one warm spare, has no reliability
        but the simulations':

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, StandbyModel
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> pair = NonRepairableRBD(
        ...     [("s", "a"), ("a", "t")], {"a": StandbyModel([unit, unit])}
        ... )
        >>> pair.is_analytically_solvable()
        True
        >>> trio = NonRepairableRBD(
        ...     [("s", "a"), ("a", "t")],
        ...     {
        ...         "a": StandbyModel([unit] * 3, k=2, dormancy_factor=0.5)
        ...     },
        ... )
        >>> trio.is_analytically_solvable()
        False
        >>> trio.get_non_analytic_nodes()
        {'a': 'StandbyModel'}
        """
        return len(self.get_non_analytic_nodes()) == 0

    def analysis_routes(self) -> Dict[str, "AnalysisRoute"]:
        """How each analysis of this RBD is computed, found without running
        it: exactly, numerically, by simulation, or not at all.

        The route follows from the method, then from the nodes' models:
        the structure is always evaluated exactly, whatever the diagram, but
        a system value is only as exact as the node values it is made of.
        So a node whose reliability is a numerical convolution makes the
        analyses built on it numerical, and one with no reliability makes
        them refuse, as it does (see ``get_non_analytic_nodes``). A refusal
        is found by the check the method itself runs, and its reason is the
        message it would raise.

        Returns
        -------
        dict[str, AnalysisRoute]
            For each public analysis, by method name: its ``route``
            (``"exact"``, ``"numerical"``, ``"simulated"`` or
            ``"refused"``), the ``reason``, and the ``nodes`` that decide it
            (see [`AnalysisRoute`][repyability.AnalysisRoute]).

        Examples
        --------
        Two units needed of three, with the third a warm spare, have no
        exact or numerical reliability, so what is built on it is refused,
        and the simulations take the diagram:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, StandbyModel
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": StandbyModel([unit] * 3, k=2, dormancy_factor=0.5),
        ...         "b": unit,
        ...     },
        ... )
        >>> routes = rbd.analysis_routes()
        >>> routes["sf"].route, routes["sf"].nodes
        ('refused', ('a',))
        >>> routes["structural_importance"].route
        'exact'
        >>> routes["mean_time_to_failure_interval"].route
        'simulated'
        """
        from repyability.rbd import routes as r

        nodes = {n: r.model_route(m) for n, m in self.reliabilities.items()}
        out: Dict[str, r.AnalysisRoute] = {}

        def give(names, route) -> None:
            for name in names:
                out[name] = route

        def built(route, reason):
            return r.with_nodes(route, reason, nodes, "reliabilities")

        grouped = bool(self.ccf_groups)
        give(
            (
                "sf",
                "ff",
                "reliability",
                "unreliability",
                "Hf",
                "cs",
                "node_sf",
                "node_ff",
            ),
            built(
                r.EXACT,
                "The structure function over the node reliabilities, "
                "exactly"
                + (
                    ", summed over the common-cause groups' outcomes."
                    if grouped
                    else "."
                ),
            ),
        )
        give(
            ("df", "hf"),
            built(
                r.NUMERICAL,
                "The exact reliability, differentiated by central "
                "differences.",
            ),
        )
        fixed = r.refusal(self._require_time_varying)
        give(
            ("time_to_reliability", "bx_life", "qf"),
            (
                r.refused(fixed)
                if fixed
                else built(
                    r.NUMERICAL,
                    "The exact reliability, inverted by root-finding.",
                )
            ),
        )
        through = (
            " A common-cause group's member is conditioned on through the "
            "groups' outcomes."
            if grouped
            else ""
        )
        give(
            (
                "birnbaum_importance",
                "improvement_potential",
                "risk_achievement_worth",
                "risk_reduction_worth",
                "criticality_importance",
            ),
            built(
                r.EXACT,
                "The exact system reliability, with each node working and "
                "failed." + through,
            ),
        )
        give(
            ("fussell_vesely",),
            built(
                r.EXACT,
                "The exact probability that a minimal cut set containing "
                "each node has failed, over the system's unreliability "
                "(method='rare_event' sums the cut sets' probabilities "
                "instead)"
                + (
                    ", summed over the common-cause groups' outcomes."
                    if grouped
                    else "."
                ),
            ),
        )
        give(
            ("joint_importance",),
            built(
                r.EXACT,
                (
                    "The exact system reliability given each of the pair "
                    "working and failed, a common-cause group's members "
                    "conditioned on their states through the groups' "
                    "outcomes."
                    if grouped
                    else "Each node's exact Birnbaum importance with the "
                    "other node held working, less with it held failed."
                ),
            ),
        )
        give(
            ("differential_importance",),
            built(
                r.EXACT,
                "The exact Birnbaum importance of each node (or, for a "
                "proportional change, its criticality importance), shared "
                "out; over='parameters', parameter_sensitivity's "
                "derivatives." + through,
            ),
        )
        differenced = sorted(
            (
                str(node)
                for node, model in self.reliabilities.items()
                if node not in self.in_or_out
                and node not in self._junctions()
                and parametric_spec(model) is None
            )
        )
        give(
            ("reliability_rate",),
            built(
                r.NUMERICAL if grouped or differenced else r.EXACT,
                "Each node's Birnbaum importance times its failure density, "
                "its model's own"
                + (
                    f" (differences of the reliability for {differenced})"
                    if differenced
                    else ""
                )
                + (
                    "; a common-cause group's part by differences of the "
                    "system with its members' lives moved on."
                    if grouped
                    else "."
                ),
            ),
        )
        failures = r.refusal(self._require_failures)
        out["barlow_proschan_importance"] = (
            r.refused(failures)
            if failures
            else built(
                r.NUMERICAL,
                "Each node's Birnbaum importance, integrated against its "
                "own failures over time.",
            )
        )
        out["parameter_sensitivity"] = built(
            r.NUMERICAL,
            "The exact Birnbaum importance times each parameter's "
            "derivative, by differences (composite nodes are left out)."
            + (
                " A common-cause group's parameters, and its model's, by "
                "differences of the exact system reliability."
                if grouped
                else ""
            ),
        )
        out["structural_importance"] = r.AnalysisRoute(
            r.EXACT, "From the structure alone."
        )
        stateless = [
            n
            for n, m in self.reliabilities.items()
            if not self._node_is_stateable(m)
        ]
        note = (
            f" A state cannot be given for {r._names(stateless)} (standby, "
            "load-sharing, repeated and nested nodes)."
            if stateless
            else ""
        )
        if grouped:
            note += (
                " A common-cause group's members are given one state "
                "(alive, at one age): its causes share the members' "
                "hazard from that age."
            )
        states = r.refusal(self._require_ccf_states)
        give(
            ("sf_given_state", "importances_given_state"),
            (
                r.refused(states)
                if states
                else built(
                    r.EXACT,
                    "The exact system reliability over each node's "
                    "reliability given its state." + note,
                )
            ),
        )
        out["remaining_life"] = (
            r.refused(states or fixed or "")
            if states or fixed
            else built(
                r.NUMERICAL,
                "The reliability given the state, inverted by root-finding."
                + note,
            )
        )
        lifetimes = r.refusal(self._require_lifetimes)
        out["mean_residual_life"] = (
            r.refused(states or lifetimes or "")
            if states or lifetimes
            else built(
                r.NUMERICAL,
                "The reliability given the state, integrated by quadrature "
                "(to about 1e-10)." + note,
            )
        )
        capacity = r.refusal(self._require_capacity) or r.refusal(
            self._require_capacity_outside_groups
        )
        out["capacity_distribution"] = (
            r.refused(capacity)
            if capacity
            else built(
                r.EXACT,
                "The exact distribution of the system's capacity from the "
                "node reliabilities.",
            )
        )
        no_capacity = r.refusal(self._require_numbered_capacities) or (
            r.refusal(self._require_capacity)
        )
        out["system_capacity"] = (
            r.refused(no_capacity)
            if no_capacity
            else r.AnalysisRoute(
                r.EXACT,
                "The exact distribution of the system's capacity from the "
                "node probabilities given.",
            )
        )
        out["system_probability"] = r.AnalysisRoute(
            r.EXACT,
            "The structure function over the node probabilities given.",
        )
        out["importance"] = r.AnalysisRoute(
            r.EXACT,
            "The structure function's derivatives and values over the node "
            "probabilities given.",
        )
        out["path_set_probabilities"] = r.AnalysisRoute(
            r.EXACT, "From the node probabilities given."
        )
        allocation = r.AnalysisRoute(
            r.NUMERICAL,
            "A solver over the exact system probability, from the node "
            "probabilities given (not the node models).",
        )
        give(
            (
                "improvement_allocation",
                "equal_allocation",
                "simple_allocation",
                "cost_based_allocation",
            ),
            allocation,
        )
        series = r.refusal(self._require_series)
        out["minimum_effort_allocation"] = (
            r.refused(series) if series else allocation
        )
        give(
            ("agree_allocation", "feasibility_allocation"),
            r.refused(series) if series else r.SHARED_OUT,
        )
        groups_drawn = (
            " The common-cause groups are in each draw, and their models may "
            "be drawn too."
            if grouped
            else ""
        )
        bayesian = [
            node
            for node in self.nodes
            if isinstance(self.reliabilities[node], PosteriorPredictive)
        ]
        groups_drawn += (
            f" A Bayesian block ({', '.join(map(repr, bayesian))}) is drawn "
            "from its posterior, a credible band, its nominal value the "
            "posterior predictive."
            if bayesian
            else ""
        )
        # Each draw is worked out exactly, from the drawn nodes'
        # reliabilities: refused, as sf is, where a node has none.
        out["sf_uncertainty"] = built(
            r.SIMULATED,
            "The node parameters drawn from their uncertainty, and the exact "
            "system reliability for each draw." + groups_drawn,
        )
        out["uncertainty_importance"] = built(
            r.NUMERICAL,
            "The delta method: the exact quantity's derivative in each "
            "uncertain parameter, by central differences, with their "
            "covariance (method='sobol' estimates Sobol indices from draws "
            "instead)."
            + groups_drawn
            + (
                " The delta method refuses a Bayesian block, which has a "
                "posterior, not one value of its parameters to move: "
                "method='sobol' takes it."
                if bayesian
                else ""
            ),
        )
        no_lifetimes = r.refusal(self._require_lifetimes)
        out["mean_uncertainty"] = (
            r.refused(no_lifetimes)
            if no_lifetimes
            else built(
                r.SIMULATED,
                "The node parameters drawn from their uncertainty, and the "
                "exact MTTF for each draw (the area under its reliability)."
                + groups_drawn,
            )
        )
        no_time = fixed
        give(
            ("time_to_reliability_uncertainty", "bx_life_uncertainty"),
            (
                r.refused(no_time)
                if no_time
                else built(
                    r.SIMULATED,
                    "The node parameters drawn from their uncertainty, and "
                    "the time found exactly for each draw, by root-finding "
                    "on its reliability." + groups_drawn,
                )
            ),
        )
        independent = (
            " The members of a common-cause group that splits a failure "
            "probability are sampled independently: the common cause is "
            "left out."
            if any(g.model.basis == "probability" for g in self.ccf_groups)
            else ""
        ) + (
            " A common-cause group that splits the failure rate is drawn "
            "with its shared shocks."
            if self._rate_groups()
            else ""
        )
        draws = r.refusal(self._require_group_draws)
        batched = self._row_sampler() is not None
        out["random"] = (
            r.refused(draws)
            if draws
            else r.AnalysisRoute(
                r.SIMULATED,
                (
                    "Monte-Carlo lifetimes, drawn in batches."
                    if batched
                    else "Monte-Carlo lifetimes, one at a time, as some "
                    "nodes' draws cannot be batched; antithetic sampling is "
                    "refused."
                )
                + independent,
            )
        )
        lifetimes = r.refusal(self._require_lifetimes)
        grouped_inside = tuple(
            n
            for n, m in self.reliabilities.items()
            if isinstance(m, NonRepairableRBD) and m._grouped("probability")
        )
        give(
            ("mean", "mean_time_to_failure"),
            (
                r.refused(lifetimes, grouped_inside)
                if lifetimes
                else built(
                    r.NUMERICAL,
                    "The exact reliability, integrated over time by adaptive "
                    "Gauss-Legendre quadrature (to about 1e-10, relative).",
                )
            ),
        )
        message = r.refusal(self._rare_event_sampler)
        out["unreliability_interval"] = (
            r.refused(message)
            if message
            else r.AnalysisRoute(
                r.SIMULATED,
                "Simulated lifetimes, by the method chosen: plain sampling "
                "for a probability that is not small, subset simulation "
                "otherwise.",
            )
        )
        out["random_block"] = (
            r.refused(draws)
            if draws
            else r.AnalysisRoute(
                r.SIMULATED,
                "A block of the Monte-Carlo lifetimes random draws with "
                "n_jobs." + independent,
            )
        )
        no_lives = r.refusal(self._require_varying_lifetimes)
        out["mean_time_to_failure_interval"] = (
            r.refused(no_lives or draws or "")
            if no_lives or draws
            else r.AnalysisRoute(
                r.SIMULATED,
                "The mean of Monte-Carlo lifetimes (see random), with its "
                "confidence interval." + independent,
            )
        )
        replay = r.refusal(self._require_replayable)
        # A diagram too meshed to work out has no exact MTTF, so compare
        # simulates it (#236).
        if (
            out["mean"].route in (r.EXACT, r.NUMERICAL)
            and self._too_meshed() is None
        ):
            out["compare"] = r.AnalysisRoute(
                out["mean"].route,
                "The difference of the two systems' MTTFs (see mean), where "
                "the other's is worked out too (#236); otherwise, or with "
                "method='simulate', Monte-Carlo lifetimes of both systems, "
                "with common random numbers.",
            )
        elif replay:
            out["compare"] = r.refused(replay)
        else:
            out["compare"] = r.AnalysisRoute(
                r.SIMULATED,
                "Monte-Carlo lifetimes of both systems, with common random "
                "numbers." + independent,
            )
        means = {n: r.mean_route(m) for n, m in self.reliabilities.items()}
        refusals = {
            n: how for n, (route, how) in means.items() if route == r.REFUSED
        }
        out["node_mttf"] = (
            r.refused(next(iter(refusals.values())), tuple(refusals))
            if refusals
            else r.with_nodes(
                r.EXACT, "Each node's own mean lifetime.", means, "means"
            )
        )
        give(
            ("allocate_redundancy", "redundancy_front"),
            built(
                r.EXACT,
                "Each candidate's exact system reliability, searched "
                "exactly or greedily. Cold standby copies (strategy "
                "'cold' or 'choose') are scored as a StandbyModel, "
                "numerically, or simulated for a node that needs two "
                "or more copies of different kinds working."
                + (
                    " A common-cause group member's copies join its group: "
                    "a BetaFactor group's, active and of the member's own "
                    "model (others refuse)."
                    if grouped
                    else ""
                ),
            ),
        )
        out["allocate_reliability_redundancy"] = built(
            r.NUMERICAL,
            "Branch and bound over the copies, and SLSQP over the "
            "reliabilities, of the exact system reliability."
            + (
                " The common-cause groups are summed over their outcomes; "
                "a group's member cannot be chosen a reliability (refused)."
                if grouped
                else ""
            ),
        )
        out["tornado"] = built(
            r.EXACT,
            "The exact reliability with each parameter at its low and at "
            "its high, the RBD rebuilt"
            + (
                ", summed over the common-cause groups' outcomes."
                if grouped
                else "."
            ),
        )
        # Each node's own values need no structure; the uncertainty's draws
        # are each worked out exactly.
        return with_importances(
            self._meshed_routes(
                out,
                ("node_sf", "node_ff", "node_mttf"),
                drawn=(
                    "sf_uncertainty",
                    "mean_uncertainty",
                    "time_to_reliability_uncertainty",
                    "bx_life_uncertainty",
                ),
            )
        )

    def random(
        self,
        size,
        seed=None,
        *,
        antithetic: bool = False,
        n_jobs: Optional[int] = None,
    ):
        """Draw ``size`` random system lifetimes (Monte-Carlo).

        Each node's lifetime is drawn independently from its own model's
        ``random``, and the system fails when its last working minimal path
        set breaks: each sample is the maximum, over the minimal path sets,
        of the minimum lifetime of the path set's members (k-out-of-n and
        repeated nodes are accounted for). When every
        node's draws can be replayed as one block (e.g. surpyval parametric
        distributions, and composite nodes built from them), all samples
        are computed at once; otherwise they are simulated one at a time by
        failing nodes in time order until the system fails. Both paths draw
        the same random numbers in the same order, so they give identical
        results. Either way the system is worked out through the diagram's
        modules, without listing its path sets, so a large redundant diagram
        is sampled about as fast as a small one.

        A common-cause group that splits the failure rate
        (``basis="rate"``) is drawn with its shared shocks: in the
        members' cumulative hazard each cause strikes at an exponential
        time, and a member fails at the first of its causes, through its
        model's quantile function. A group that splits a probability (the
        default) is left out, without a warning: its basic-event model
        assumes a small failure probability, while a lifetime runs to
        ``Q = 1``. The same applies to ``mean(method="simulate")``,
        ``mean_time_to_failure_interval`` and ``compare``; the exact
        ``mean`` refuses such a group.
        A fixed-probability node fails at the start (a lifetime of 0), with
        its probability, or never (``inf``), as ``sf`` takes it.

        Parameters
        ----------
        size : int
            Number of system lifetimes to draw.
        seed : int or None, optional
            If given, seeds numpy's global RNG for the duration of the draw so
            the result is reproducible (surpyval's ``.random`` uses the global
            RNG); the caller's RNG state is restored afterwards. By default
            None (non-reproducible).
        antithetic : bool, optional
            Draw the lifetimes in antithetic pairs, by default False: the
            second of each pair (samples ``2i`` and ``2i + 1``) is drawn
            from ``1 - u`` for every uniform ``u`` the first drew. Each
            lifetime is still a correct draw, but the two of a pair are
            negatively correlated (for a system whose lifetime rises with
            its nodes'), so their mean varies less than two independent
            draws'. The pairs, not the lifetimes, are independent: estimate
            a standard error from the pairs' means. ``size`` must be even,
            and every node's draws must be replayable (as for the batched
            sampling above), else ``NotImplementedError``.
        n_jobs : int, optional
            Draw in parallel, in blocks of ``RANDOM_BLOCK`` (10_000)
            lifetimes, each seeded in turn from ``seed``, over ``n_jobs``
            processes (-1: one per CPU). The blocks are the same however
            many processes draw them, so the lifetimes do not depend on
            ``n_jobs`` (any number, 1 included), but they differ from a
            draw without it. By default None: one draw in this process.

        Returns
        -------
        numpy.ndarray
            ``size`` system lifetimes; ``inf`` in a sample where the system
            never fails (e.g. through a perfectly reliable path).

        Raises
        ------
        ValueError
            If ``size`` is not a positive integer (even, with
            ``antithetic``), or ``n_jobs`` is not a positive integer or -1.
        NotImplementedError
            If ``antithetic`` is asked for and a node's draws cannot be
            replayed from uniforms (a node model sampled its own way).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> lifetimes = rbd.random(5, seed=1)
        >>> lifetimes.shape
        (5,)
        >>> bool((lifetimes == rbd.random(5, seed=1)).all())
        True
        """
        montecarlo.check_count(size, antithetic, "size")
        if not antithetic and n_jobs is None:
            with numpy_seed(seed):
                return self._draw(size)
        jobs = None if n_jobs is None else montecarlo.jobs(n_jobs)
        return self._simulate_lifetimes(size, seed, antithetic, jobs, None)

    def random_block(
        self, block: int, seed: int, *, antithetic: bool = False
    ) -> np.ndarray:
        """Block ``block`` of the lifetimes ``random(size, seed=seed,
        n_jobs=...)`` draws: lifetimes ``block * RANDOM_BLOCK`` to
        ``(block + 1) * RANDOM_BLOCK - 1`` of them, for any ``n_jobs``.

        With ``n_jobs``, ``random`` draws its lifetimes in blocks of
        ``RANDOM_BLOCK`` (10 000), each seeded from ``seed`` and its
        position alone. This draws one, so a large draw can be split across
        machines, or any block of it drawn again to check it. A last,
        shorter block of a draw is the start of the full block.

        Parameters
        ----------
        block : int
            The block's position, from 0.
        seed : int
            The draw's seed, required.
        antithetic : bool, optional
            Draw in antithetic pairs, as ``random`` does with
            ``antithetic=True``, by default False.

        Returns
        -------
        numpy.ndarray
            The block's ``RANDOM_BLOCK`` lifetimes.

        Raises
        ------
        ValueError
            If ``block`` is not a whole number of at least 0, or ``seed``
            is None.
        NotImplementedError
            As for ``random`` with ``antithetic``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> whole = rbd.random(30_000, seed=5, n_jobs=1)
        >>> second = rbd.random_block(1, seed=5)
        >>> bool((second == whole[10_000:20_000]).all())
        True
        """
        if (
            isinstance(block, bool)
            or not isinstance(block, (int, np.integer))
            or block < 0
        ):
            raise ValueError(
                f"block must be a whole number of at least 0, got {block!r}."
            )
        if seed is None:
            raise ValueError(
                "A block needs the draw's seed: the blocks of a draw share it."
            )
        # The block-th of the seeds random spawns in turn (see block_seed).
        seeds = np.random.SeedSequence(seed, spawn_key=(int(block),))
        block_seed = int(seeds.generate_state(1, dtype=np.uint32)[0])
        return _random_block((self, RANDOM_BLOCK, block_seed, antithetic))

    def _draw(self, size, antithetic: bool = False) -> np.ndarray:
        """``size`` lifetimes from numpy's global RNG as it stands."""
        self._require_group_draws()
        if antithetic:
            return self._random_antithetic(size)
        fast = self._random_vectorised(size)
        if fast is not None:
            return fast
        return self._random_by_events(size)

    def _random_antithetic(self, size) -> np.ndarray:
        """``size`` (even) lifetimes in antithetic pairs: the second of
        each pair drawn from ``1 - u`` for the first's uniforms ``u``."""
        sampler = self._row_sampler()
        if sampler is None:
            raise NotImplementedError(
                "Antithetic sampling needs every node's draws to be "
                "replayable from uniforms (surpyval parametric distributions "
                "and the composite nodes built from them)."
            )
        out = np.empty(size)
        for first, rows in _row_blocks(size // 2, sampler.width):
            u = np.random.random_sample((rows, sampler.width))
            out[2 * first : 2 * (first + rows) : 2] = sampler.draw(u)
            out[2 * first + 1 : 2 * (first + rows) : 2] = sampler.draw(1.0 - u)
        _check_lifetimes(out)
        return out

    def _simulate_lifetimes(
        self,
        n: int,
        seed,
        antithetic: bool,
        jobs: Optional[int],
        stop: Optional[Callable[[np.ndarray], int]],
    ) -> np.ndarray:
        """``n`` lifetimes, then more while ``stop`` (given those so far)
        asks for them: in this process from numpy's global RNG (seeded,
        then restored, with a seed), or, with ``jobs``, in seeded blocks
        over that many processes. Either way a run that stops at ``m``
        lifetimes draws those it would in a run of ``m`` from the start,
        in blocks of that run's first ``n``."""
        seeds = np.random.SeedSequence(seed) if jobs is not None else None
        executor = (
            montecarlo.process_pool(
                jobs,
                initializer=_start_worker,
                initargs=(montecarlo.dumps(self),),
            )
            if jobs is not None and jobs > 1
            else None
        )
        parts: List[np.ndarray] = []
        try:
            with numpy_seed(seed if jobs is None else None):
                batch = n
                while batch:
                    if seeds is None:
                        parts.append(self._draw(batch, antithetic))
                    else:
                        tasks = [
                            (
                                None if executor is not None else self,
                                size,
                                montecarlo.block_seed(seeds),
                                antithetic,
                            )
                            for size in montecarlo.blocks(batch, RANDOM_BLOCK)
                        ]
                        if executor is None:
                            parts.extend(map(_random_block, tasks))
                        else:
                            parts.extend(executor.map(_random_block, tasks))
                    batch = 0 if stop is None else stop(np.concatenate(parts))
        finally:
            if executor is not None:
                executor.shutdown()
        return np.concatenate(parts)

    def _random_vectorised(self, size) -> Optional[np.ndarray]:
        """``random(size)`` without the per-sample event loop, when every
        node's draws can be replayed in one block (see :meth:`_row_sampler`);
        otherwise ``None`` (nothing is drawn)."""
        sampler = self._row_sampler()
        if sampler is None:
            return None
        state = np.random.get_state()
        out = np.empty(size)
        for first, rows in _row_blocks(size, sampler.width):
            out[first : first + rows] = sampler.draw(
                np.random.random_sample((rows, sampler.width))
            )
        if np.isnan(out).any():
            # The event loop's ordering of NaN times is not reproducible
            # here; rewind and let it run.
            np.random.set_state(state)
            return None
        return out

    def _row_sampler(self) -> Optional[RowSampler]:
        """This RBD's ``random(1)`` as a :class:`RowSampler`, when every
        node's draws can be replayed that way (which also lets an RBD nested
        as a node be batched); otherwise ``None``.

        A coherent system fails when its last intact path set breaks, so its
        lifetime is the max over minimal path sets of the min of their
        members' lifetimes: the same value the event loop finds. It is
        worked out through the diagram's modules, without listing the path
        sets: a series module fails at its members' first failure, a
        parallel one at their last, and a k-out-of-n one at the failure that
        leaves fewer than ``k`` working. A sample in which any node drew NaN
        comes out NaN, so that the caller falls back to the event loop,
        which orders NaN times its own way.
        """
        draws = self._draw_order()
        samplers: list[RowSampler] = []
        for drawn in draws:
            node_sampler = (
                self._group_sampler(drawn)
                if isinstance(drawn, CCFGroup)
                else row_sampler(self.reliabilities[drawn])
            )
            if node_sampler is None:
                return None
            samplers.append(node_sampler)
        structure = self._decomposition()

        def sample(u):
            size = len(u)
            lifetimes, start = {}, 0
            for drawn, sampler in zip(draws, samplers):
                end = start + sampler.width
                lives = sampler.draw(u[:, start:end])
                if isinstance(drawn, CCFGroup):
                    for i, member in enumerate(drawn.members):
                        lifetimes[member] = lives[:, i]
                else:
                    lifetimes[drawn] = lives
                start = end
            out = np.array(structure.lifetime(lifetimes, size), dtype=float)
            for lifetime in lifetimes.values():
                out[np.isnan(lifetime)] = np.nan
            return out

        return RowSampler(sum(s.width for s in samplers), sample)

    def _rate_groups(self) -> list:
        """The common-cause groups that split the failure rate, whose
        shared shocks the simulations draw."""
        return [g for g in self.ccf_groups if g.model.basis == "rate"]

    def _draw_order(self) -> list:
        """What a sample draws, in order: each component in the diagram's
        order, except that the members of a group splitting the failure
        rate are drawn together, as the group, where its first member
        comes."""
        grouped = {m: g for g in self._rate_groups() for m in g.members}
        order: list = []
        for node in self._components():
            group = grouped.get(node)
            if group is None:
                order.append(node)
            elif all(group is not other for other in order):
                order.append(group)
        return order

    def _group_sampler(self, group: CCFGroup) -> Optional[RowSampler]:
        """A group splitting the failure rate, drawn: one column of
        lifetimes per member, in the group's order, or None if the members'
        model has no quantile function to draw through.

        In the cumulative hazard ``H = -log R`` of the members' model, each
        member's own causes strike at an exponential time of rate ``c_1``
        (their fraction of its hazard) and each shared cause at one of
        rate ``c``, the same for the members it fails; a member fails at
        the first to strike it, ``e``, which is exponential with rate 1, so
        its lifetime ``qf(1 - exp(-e))`` follows its own model. A row takes
        one uniform per member, then one per shared cause."""
        inverse = inverse_sampler(self.reliabilities[group.members[0]])
        if inverse is None:
            return None
        members = group.members
        m = len(members)
        own, causes = group.model._causes(members)
        causes = [(struck, c) for struck, c in causes if c > 0.0]
        columns = [
            [i for i, member in enumerate(members) if member in struck]
            for struck, _ in causes
        ]

        def draw(u):
            if own > 0.0:
                hazard = -np.log1p(-u[:, :m]) / own
            else:
                hazard = np.full((len(u), m), np.inf)
            for j, (_, c) in enumerate(causes):
                shock = -np.log1p(-u[:, m + j]) / c
                for i in columns[j]:
                    hazard[:, i] = np.minimum(hazard[:, i], shock)
            failed = -np.expm1(-hazard)
            return np.column_stack(
                [column(failed, i, inverse) for i in range(m)]
            )

        return RowSampler(m + len(causes), draw)

    def _require_group_draws(self) -> None:
        """Raise unless every group splitting the failure rate, here or in
        an RBD nested in this one, can be drawn with its shared shocks
        (see ``_group_sampler``)."""
        for group in self._rate_groups():
            if self._group_sampler(group) is None:
                first = group.members[0]
                raise NotImplementedError(
                    f"Common-cause group {list(group.members)} splits the "
                    "failure rate: a simulation draws its members' "
                    "lifetimes, with their shared shocks, through their "
                    f"model's quantile function, and the model of node "
                    f"{first!r} has none (surpyval parametric distributions "
                    "do). The "
                    "exact sf, ff and mean include the group."
                )
        for model in self.reliabilities.values():
            if isinstance(model, NonRepairableRBD):
                model._require_group_draws()

    def _components(self) -> list:
        """Every node of the diagram that is a component of its own (the
        input and output included), in the diagram's order: a repeated node
        is the component it repeats, which fails once for all its
        appearances."""
        return [n for n in self.G.nodes if n not in self.repeated]

    def _random_by_events(self, size) -> np.ndarray:
        """``random(size)`` by stepping through each sample's failures in
        time order until the system fails; works for any node model."""
        out = np.zeros(size)
        draws = self._draw_order()
        groups = {
            id(drawn): cast(RowSampler, self._group_sampler(drawn))
            for drawn in draws
            if isinstance(drawn, CCFGroup)
        }
        for i in range(size):
            event_queue: PriorityQueue = PriorityQueue()
            for drawn in draws:
                if isinstance(drawn, CCFGroup):
                    sampler = groups[id(drawn)]
                    lives = sampler.draw(
                        np.random.random_sample((1, sampler.width))
                    )
                    for j, member in enumerate(drawn.members):
                        event_queue.put(
                            NodeFailure(float(lives[0, j]), member)
                        )
                    continue
                # .random(1) returns a 1-element array; take the scalar so
                # the event time orders the PriorityQueue and assigns into
                # ``out`` (NumPy >= 2 rejects assigning a 1-element array to
                # a scalar).
                model = self.reliabilities[drawn]
                one = np.asarray(model.random(1))
                time = float(one.reshape(-1)[0])
                if is_fixed_probability(model):
                    # surpyval draws an event indicator: the node fails at
                    # the start (a lifetime of 0) or never, as sf takes it.
                    time = 0.0 if time else np.inf
                event_queue.put(NodeFailure(time, drawn))

            working_nodes = {k: True for k in self._components()}
            system_working = True
            while system_working:
                if event_queue.empty():
                    # Every node has failed and the system still works: an
                    # edge joins the input to the output directly, so it
                    # never fails (as the batched path finds too).
                    time = np.inf
                    break
                failure = event_queue.get()
                time = failure.time
                working_nodes[failure.node] = False
                system_working = self.is_system_working(
                    working_nodes, method="p"
                )
            out[i] = time
        return out

    def mean(
        self,
        mc_samples: Optional[int] = None,
        seed=None,
        *,
        method: str = "exact",
        tolerance: Optional[float] = None,
        confidence: Optional[float] = None,
        max_samples: Optional[int] = None,
        antithetic: bool = False,
        n_jobs: Optional[int] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """Mean time to failure (MTTF) of the system.

        Exact by default: the area under the system reliability,
        ``MTTF = integral from 0 to infinity of R(t) dt``, with ``R`` the
        exact [`sf`][repyability.NonRepairableRBD.sf], integrated by
        adaptive Gauss-Legendre quadrature to about ``1e-10``, relative. It
        is as exact as the node reliabilities it is made of: a node whose
        reliability is a numerical convolution, or a fit to simulated
        lifetimes, brings its own error (see ``analysis_routes``). A system
        that may never fail has an infinite MTTF, ``inf``: one that needs
        only nodes some of whose units never fail (a
        limited-failure-population model, ``PerfectReliability``). A
        fixed-probability node counts as working, or failed, from the start
        and for good, as ``sf`` takes it. This is also the MTTF this RBD
        brings to another it is nested in (see ``node_mttf``).

        ``method="simulate"`` estimates the MTTF instead, as the mean of
        ``mc_samples`` simulated lifetimes (see
        [`random`][repyability.NonRepairableRBD.random], which leaves out
        common-cause groups that split a probability); the estimate's
        standard error is the
        lifetimes' standard deviation over ``sqrt(mc_samples)``.
        ``mean_time_to_failure_interval`` gives such an estimate with its
        confidence interval.

        Parameters
        ----------
        mc_samples : int, optional
            With ``method="simulate"``: the number of system lifetimes to
            simulate, by default 100_000.
        seed : int or None, optional
            With ``method="simulate"``: the seed for reproducibility (see
            ``random``), by default None.
        method : {"exact", "simulate"}, optional
            How to find the MTTF, by default ``"exact"``.
        tolerance : float, optional
            With ``method="simulate"``: simulate until the MTTF is known to
            within ``tolerance`` (in the lifetimes' units) either side, at
            ``confidence``. After the first ``mc_samples`` lifetimes, and
            each further ``mc_samples``, the run stops once the half-width of
            the confidence interval of the mean is at most ``tolerance``, or
            ``max_samples`` have been drawn (then with a RuntimeWarning). By
            default None: exactly ``mc_samples``. A run that stops at ``m``
            lifetimes gives the result of a run of ``m`` from the start
            (without ``n_jobs``).
        confidence : float, optional
            With ``method="simulate"``: the confidence level ``tolerance``
            is judged at, by default 0.95.
        max_samples : int, optional
            With ``method="simulate"``: the most lifetimes a run to
            ``tolerance`` draws, by default 100 times ``mc_samples``.
        antithetic : bool, optional
            With ``method="simulate"``: draw the lifetimes in antithetic
            pairs (see ``random``), by default False. ``mc_samples`` must
            then be even.
        n_jobs : int, optional
            With ``method="simulate"``: draw in parallel over ``n_jobs``
            processes (see ``random``), by default None.
        working_nodes : Collection[Hashable], optional
            For the exact MTTF: nodes to treat as working for good, as for
            ``sf``, by default none. (A node that works now and goes on
            ageing is given by its state: see ``mean_residual_life``.)
        broken_nodes : Collection[Hashable], optional
            For the exact MTTF: nodes to treat as failed, as for ``sf``, by
            default none.

        Returns
        -------
        float
            The MTTF (``inf`` if the system may never fail), or with
            ``method="simulate"`` its estimate.

        Raises
        ------
        ValueError
            If ``method`` is neither ``"exact"`` nor ``"simulate"``; for the
            exact MTTF, if every node is fixed-probability, so the system has
            no lifetimes; or if a simulation option is invalid (see
            ``random``; ``max_samples`` without a ``tolerance``, or smaller
            than ``mc_samples``); or if a working/broken node is not one
            ``sf`` takes, or is given with ``method="simulate"``.
        NotImplementedError
            For the exact MTTF, if the RBD (or an RBD nested in it) has
            common-cause groups that split a failure probability: they
            assume it is small (see [`CCFGroup`][repyability.CCFGroup]),
            while over a whole lifetime it runs to 1. A group splitting the
            failure rate (``basis="rate"``) is included. With
            ``method="simulate"``, if a group splitting the failure rate
            cannot be drawn (see ``random``).
        TypeError
            If a simulation option is given without ``method="simulate"``.

        Examples
        --------
        A single exponential component with failure rate 0.01 has an MTTF
        of 100:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> round(rbd.mean(), 9)
        100.0
        >>> estimate = rbd.mean(method="simulate", mc_samples=10_000, seed=1)
        >>> print(f"{estimate:.1f}")
        98.9

        Two in parallel last 100 + 100 - 50 = 150 on average:

        >>> pair = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {n: surv.Exponential.from_params([0.01]) for n in "ab"},
        ... )
        >>> round(pair.mean(), 9)
        150.0

        With one of them failed, only the other's 100 are left:

        >>> round(pair.mean(broken_nodes=["a"]), 9)
        100.0
        """
        if method == "exact":
            simulation_options(
                "mean()",
                {
                    "mc_samples": mc_samples,
                    "seed": seed,
                    "tolerance": tolerance,
                    "confidence": confidence,
                    "max_samples": max_samples,
                    "antithetic": antithetic,
                    "n_jobs": n_jobs,
                },
            )
            return self._exact_mean(
                working_nodes=working_nodes, broken_nodes=broken_nodes
            )
        if method != "simulate":
            raise ValueError(
                f"method must be 'exact' or 'simulate', got {method!r}."
            )
        if working_nodes is not None or broken_nodes is not None:
            raise ValueError(
                "working_nodes and broken_nodes are not taken with "
                "method='simulate', whose lifetimes start with every node "
                "as its model says: leave out method for the exact mean, or "
                "give the nodes held PerfectReliability or "
                "PerfectUnreliability as their models."
            )
        samples = self._mttf_samples(
            100_000 if mc_samples is None else mc_samples,
            seed,
            tolerance,
            0.95 if confidence is None else confidence,
            max_samples,
            antithetic,
            n_jobs,
        )
        return samples.mean().item()

    def _exact_mean(self, **given) -> float:
        """The exact mean life from now, the area under the system
        reliability, with what is ``given`` of its components (see
        ``_from_now``): the MTTF with nothing given."""
        now = self._from_now(**given)
        self._require_lifetimes()
        return now.mean()

    def _require_varying_lifetimes(
        self, what: str = "lifetimes to average"
    ) -> None:
        """Raise if every node is a fixed probability: the system then fails
        at the start or never, so it has no lifetimes (no ``what``: none to
        average, no failures over time)."""
        if self.is_fixed:
            raise Refused(
                "System reliability does not vary with time (all nodes are "
                f"fixed-probability): the system has no {what}."
            )

    def _require_failures(self) -> None:
        """Raise if no node fails as time goes on, so that none can bring
        the system down."""
        self._require_varying_lifetimes(
            "lifetimes, so no failures over time to share out"
        )

    def _require_lifetimes(self) -> None:
        """Raise unless the system's exact mean lifetime is defined: its
        reliability must vary with time, and hold over whole lifetimes,
        which common-cause groups that split a probability do not."""
        self._require_varying_lifetimes()
        if self._grouped("probability"):
            raise NotImplementedError(
                "The exact MTTF does not account for common-cause (CCF) "
                "groups that split a failure probability (the default "
                "basis): their models assume it is small (see CCFGroup), "
                "while over a whole lifetime it runs to 1. Split the failure "
                "rate instead (BetaFactor(beta, basis='rate'), or "
                "MGL(..., basis='rate')), which holds over the whole life; "
                "method='simulate' estimates the MTTF with the common cause "
                "left out."
            )

    def _grouped(self, basis: Optional[str] = None) -> bool:
        """Whether this RBD, or one nested in it, has common-cause groups
        (that split by ``basis``, if given)."""
        return any(
            basis is None or group.model.basis == basis
            for group in self.ccf_groups
        ) or any(
            isinstance(model, NonRepairableRBD) and model._grouped(basis)
            for model in self.reliabilities.values()
        )

    def mean_time_to_failure(
        self,
        mc_samples: Optional[int] = None,
        seed=None,
        *,
        method: str = "exact",
        tolerance: Optional[float] = None,
        confidence: Optional[float] = None,
        max_samples: Optional[int] = None,
        antithetic: bool = False,
        n_jobs: Optional[int] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """Mean time to failure (MTTF) of the system; the same as ``mean``.

        Exact by default, and with ``method="simulate"`` a Monte-Carlo
        estimate from ``mc_samples`` simulated lifetimes, which leaves out
        common-cause groups that split a probability (see
        [`mean`][repyability.NonRepairableRBD.mean]).

        Parameters
        ----------
        mc_samples : int, optional
            With ``method="simulate"``: the number of system lifetimes to
            simulate, by default 100_000.
        seed : int or None, optional
            With ``method="simulate"``: the seed for reproducibility (see
            ``random``), by default None.
        method : {"exact", "simulate"}, optional
            How to find the MTTF, by default ``"exact"``.
        tolerance : float, optional
            With ``method="simulate"``: simulate until the MTTF is known to
            within ``tolerance`` either side (see ``mean``), by default None.
        confidence : float, optional
            With ``method="simulate"``: the confidence level ``tolerance``
            is judged at, by default 0.95.
        max_samples : int, optional
            With ``method="simulate"``: the most lifetimes a run to
            ``tolerance`` draws, by default 100 times ``mc_samples``.
        antithetic : bool, optional
            With ``method="simulate"``: draw the lifetimes in antithetic
            pairs (see ``random``), by default False.
        n_jobs : int, optional
            With ``method="simulate"``: draw in parallel over ``n_jobs``
            processes (see ``random``), by default None.
        working_nodes : Collection[Hashable], optional
            For the exact MTTF: nodes to treat as working for good, as for
            ``sf``, by default none. (A node that works now and goes on
            ageing is given by its state: see ``mean_residual_life``.)
        broken_nodes : Collection[Hashable], optional
            For the exact MTTF: nodes to treat as failed, as for ``sf``, by
            default none.

        Returns
        -------
        float
            The MTTF, or its estimate.

        Raises
        ------
        ValueError, NotImplementedError, TypeError
            As for ``mean``.
        """
        if method == "exact":
            simulation_options(
                "mean_time_to_failure()",
                {
                    "mc_samples": mc_samples,
                    "seed": seed,
                    "tolerance": tolerance,
                    "confidence": confidence,
                    "max_samples": max_samples,
                    "antithetic": antithetic,
                    "n_jobs": n_jobs,
                },
            )
            return self._exact_mean(
                working_nodes=working_nodes, broken_nodes=broken_nodes
            )
        return self.mean(
            mc_samples,
            seed=seed,
            method=method,
            tolerance=tolerance,
            confidence=confidence,
            max_samples=max_samples,
            antithetic=antithetic,
            n_jobs=n_jobs,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
        )

    def unreliability_interval(
        self,
        x: float,
        *,
        method: str = "auto",
        relative_tolerance: float = 0.1,
        confidence: float = 0.95,
        max_samples: int = 10_000_000,
        seed=None,
    ) -> ConfidenceInterval:
        """The probability that the system has failed by ``x``, ``P(T <=
        x)``, estimated by simulation to a relative precision: for small
        probabilities, which plain sampling estimates slowly.

        The system's lifetime is drawn from a row of uniforms, as ``random``
        draws it (a standby or load-sharing node by its own logic), so the
        probability is an integral over the unit cube of uniforms, which
        these methods sample:

        - ``"plain"``: independent samples. For a probability ``p`` it
          takes about ``z**2 * (1 - p) / (p * relative_tolerance**2)``
          lifetimes: some 4e10 for ``p = 1e-8`` and 10 %.
        - ``"latin_hypercube"`` and ``"sobol"``: Latin hypercube samples,
          and scrambled Sobol points (randomised quasi-Monte Carlo), in
          independent replicates, the error from their spread.
        - ``"cross_entropy"``: importance sampling from a Gaussian, in the
          standard normal space of the uniforms, shifted towards failure by
          the cross-entropy method, the samples weighted by the likelihood
          ratio.
        - ``"subset"``: subset simulation: ``p`` as a product of
          conditional probabilities of failing by ever earlier times, each
          about 0.1, sampled by Markov chains, in independent runs.
        - ``"auto"`` (the default): plain sampling when a pilot of 20 000
          lifetimes sees at least 50 failures; else the cross-entropy
          method when the system fails in at most 8 ways (minimal cut
          sets), each of components that are distributions; else subset
          simulation (see the guide's measurements). The cross-entropy
          method's mixture follows each way of failing it is fitted to,
          and misses the others: asked for directly on a system with more,
          it underestimates, with an interval that does not show it.

        Each runs until the half-width of the interval is at most
        ``relative_tolerance`` times the estimate, or ``max_samples``
        lifetimes are spent (with a ``RuntimeWarning``). Where the exact
        unreliability is known, ``ff(x)`` gives it at once, to full
        precision however small it is; this method is
        for diagrams whose nodes are simulated (a standby or load-sharing
        node without a closed form), and for checking.

        Parameters
        ----------
        x : float
            The time, at least 0.
        method : str, optional
            ``"auto"``, ``"plain"``, ``"latin_hypercube"``, ``"sobol"``,
            ``"cross_entropy"`` or ``"subset"``, by default ``"auto"``.
        relative_tolerance : float, optional
            The half-width of the interval to reach, relative to the
            estimate, by default 0.1.
        confidence : float, optional
            The interval's confidence level, by default 0.95.
        max_samples : int, optional
            The most lifetimes to draw, by default 10 000 000.
        seed : int, optional
            Seeds the simulation, by default None (not reproducible).

        Returns
        -------
        ConfidenceInterval
            The estimate, its interval (within [0, 1]) and standard error,
            the lifetimes drawn (``n_samples``), and the method used
            (``method``).

        Raises
        ------
        ValueError
            If ``x`` is not a number of at least 0, ``method`` is unknown,
            or ``relative_tolerance``, ``confidence`` or ``max_samples`` is
            out of range.
        NotImplementedError
            If a node's draws cannot be replayed from uniforms (a model that
            draws its own random numbers), or the diagram has common-cause
            groups that split a probability, which the simulation leaves
            out (a group splitting the failure rate is drawn).

        Examples
        --------
        Three units, any two of which keep the system up, fail by 10 with
        probability about 3e-6:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, PerfectReliability
        >>> unit = surv.Weibull.from_params([1000.0, 1.5])
        >>> rbd = NonRepairableRBD(
        ...     [("s", n) for n in "abc"] + [(n, "v") for n in "abc"]
        ...     + [("v", "t")],
        ...     {"a": unit, "b": unit, "c": unit, "v": PerfectReliability},
        ...     k={"v": 2},
        ... )
        >>> estimate = rbd.unreliability_interval(10.0, seed=1)
        >>> estimate.method
        'cross_entropy'
        >>> bool(abs(estimate.estimate / rbd.ff(10.0) - 1) < 0.2)
        True
        """
        from repyability.rbd import rare_event

        if (
            isinstance(x, bool)
            or not isinstance(x, (int, float, np.number))
            or not 0.0 <= float(x) < math.inf
        ):
            raise ValueError(f"x must be a time of at least 0, got {x!r}.")
        if method not in ("auto",) + rare_event.METHODS:
            raise ValueError(
                "method must be 'auto', "
                + ", ".join(repr(m) for m in rare_event.METHODS)
                + f", got {method!r}."
            )
        if not 0.0 < relative_tolerance < 1.0:
            raise ValueError(
                "relative_tolerance must be in (0, 1), got "
                f"{relative_tolerance!r}."
            )
        if not 0.0 < confidence < 1.0:
            raise ValueError(
                f"confidence must be in (0, 1), got {confidence!r}."
            )
        montecarlo.check_count(max_samples, False, "max_samples")
        sampler = self._rare_event_sampler()
        result, used = rare_event.estimate(
            sampler.draw,
            sampler.width,
            float(x),
            method,
            float(relative_tolerance),
            float(confidence),
            int(max_samples),
            seed,
            self._few_failure_modes,
        )
        z = float(montecarlo.z_value(confidence))
        half = z * result.standard_error
        return ConfidenceInterval(
            estimate=result.p,
            lower=max(0.0, result.p - half),
            upper=min(1.0, result.p + half),
            confidence=confidence,
            standard_error=result.standard_error,
            n_samples=result.lifetimes,
            method=used,
        )

    def _few_failure_modes(self) -> bool:
        """Whether the system fails in few enough ways for the
        cross-entropy method (see ``rare_event.choose``): at most
        ``rare_event.MIXTURE`` minimal cut sets, of components that are
        each a distribution (or never or always fail), counted for a
        diagram of at most 40 components, with no common-cause group whose
        shared shocks fail several components at once."""
        from repyability.rbd import rare_event

        components = [n for n in self._components() if n not in self.in_or_out]
        if len(components) > 40 or self._rate_groups():
            return False
        for node in components:
            model = self.reliabilities[node]
            if model in (PerfectReliability, PerfectUnreliability):
                continue
            if inverse_sampler(model) is None:
                return False
        return len(self.get_min_cut_sets()) <= rare_event.MIXTURE

    def _rare_event_sampler(self) -> RowSampler:
        """The lifetimes as a function of rows of uniforms, for
        ``unreliability_interval``: raise if there are common-cause groups
        (which the simulation leaves out), or if a node's draws do not
        follow the uniforms (a model drawing its own random numbers)."""
        if self._grouped("probability"):
            raise NotImplementedError(
                "The simulated lifetimes leave out common-cause groups that "
                "split a failure probability, so they do not estimate this "
                "diagram's unreliability; ff(x) includes the groups exactly "
                "(and a group splitting the failure rate, basis='rate', is "
                "simulated too)."
            )
        self._require_group_draws()
        sampler = self._row_sampler()
        replayable = False
        if sampler is not None:
            # The same uniforms must give the same lifetimes: a model that
            # draws its own random numbers does not.
            u = np.random.default_rng(0).random((16, sampler.width))
            state = np.random.get_state()
            try:
                replayable = np.array_equal(
                    sampler.draw(u), sampler.draw(u), equal_nan=True
                )
            finally:
                np.random.set_state(state)
        if sampler is None or not replayable:
            raise NotImplementedError(
                "Estimating a small unreliability needs every node's "
                "lifetime drawn from uniforms (surpyval parametric "
                "distributions, and the composite nodes built from them); "
                "a node here draws its own random numbers."
            )
        return sampler

    def mean_time_to_failure_interval(
        self,
        mc_samples: Optional[int] = None,
        confidence: float = 0.95,
        seed=None,
        *,
        tolerance: Optional[float] = None,
        max_samples: Optional[int] = None,
        antithetic: bool = False,
        n_jobs: Optional[int] = None,
    ) -> ConfidenceInterval:
        """Monte-Carlo MTTF estimate with a confidence interval.

        ``mean`` gives the MTTF exactly; this estimates it by simulation, as
        ``mean(method="simulate")`` does, and says how precise the estimate
        is. The MTTF is the mean of ``mc_samples`` simulated system lifetimes
        (see [`random`][repyability.NonRepairableRBD.random]; common-cause
        groups are ignored). By the central limit theorem its sampling
        error is normal with standard error
        ``sample std / sqrt(mc_samples)`` (of the antithetic pairs' means,
        over the square root of their number, with ``antithetic``), from
        which the two-sided interval ``estimate +/- z * standard_error`` is
        built; the lower bound is clipped at 0. The interval describes the
        simulation error only, not uncertainty in the node models.

        Parameters
        ----------
        mc_samples : int, optional
            Number of Monte-Carlo samples, by default 100_000.
        confidence : float, optional
            The confidence level, in (0, 1), by default 0.95.
        seed : int or None, optional
            Seed for reproducibility (see ``random``), by default None.
        tolerance : float, optional
            Simulate until the interval is at most ``tolerance`` either side
            of the estimate: after the first ``mc_samples`` lifetimes, and
            each further ``mc_samples``, the run stops once it is, or once
            ``max_samples`` have been drawn (then with a RuntimeWarning). By
            default None: exactly ``mc_samples``. Without ``n_jobs``, a run
            that stops at ``m`` lifetimes gives the result of a run of ``m``
            from the start.
        max_samples : int, optional
            The most lifetimes a run to ``tolerance`` draws, by default 100
            times ``mc_samples``.
        antithetic : bool, optional
            Draw the lifetimes in antithetic pairs (see ``random``), by
            default False: a narrower interval for the same number of
            lifetimes, when the system's lifetime rises with its nodes' (as
            a coherent system's does). ``mc_samples`` must then be even.
        n_jobs : int, optional
            Draw in parallel over ``n_jobs`` processes (-1: one per CPU; see
            ``random``), by default None. The result does not depend on the
            number of processes.

        Returns
        -------
        ConfidenceInterval
            The estimate, bounds, confidence level, standard error and
            sample count (see
            [`ConfidenceInterval`][repyability.ConfidenceInterval]).

        Raises
        ------
        ValueError
            If ``confidence`` is not in (0, 1), ``mc_samples`` is fewer
            than 2 (an interval needs two lifetimes; two pairs, with
            ``antithetic``), or another option is invalid (see ``mean``).
        NotImplementedError
            With ``antithetic``, if a node's draws cannot be replayed from
            uniforms.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> ci = rbd.mean_time_to_failure_interval(mc_samples=10_000, seed=1)
        >>> print(f"{ci.estimate:.1f} ({ci.lower:.1f}, {ci.upper:.1f})")
        98.9 (96.9, 100.8)

        Simulate until the MTTF is known to within 0.5 either side:

        >>> ci = rbd.mean_time_to_failure_interval(
        ...     mc_samples=10_000, seed=1, tolerance=0.5
        ... )
        >>> ci.n_samples, round(ci.upper - ci.estimate, 2)
        (160000, 0.49)
        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        samples = self._mttf_samples(
            100_000 if mc_samples is None else mc_samples,
            seed,
            tolerance,
            confidence,
            max_samples,
            antithetic,
            n_jobs,
            least=2,
        )
        estimate = float(samples.mean())
        standard_error = montecarlo.standard_error(samples, antithetic)
        z = montecarlo.z_value(confidence)
        return ConfidenceInterval(
            estimate=estimate,
            lower=max(0.0, estimate - z * standard_error),
            upper=estimate + z * standard_error,
            confidence=confidence,
            standard_error=standard_error,
            n_samples=len(samples),
            method="simulated",
        )

    def _mttf_samples(
        self,
        mc_samples,
        seed,
        tolerance,
        confidence,
        max_samples,
        antithetic: bool,
        n_jobs,
        least: int = 1,
    ) -> np.ndarray:
        """The simulated lifetimes an MTTF estimate is the mean of (at
        least ``least`` of them)."""
        self._require_varying_lifetimes()
        montecarlo.check_count(mc_samples, antithetic, "mc_samples", least)
        if (
            tolerance is None
            and max_samples is None
            and not antithetic
            and n_jobs is None
        ):
            return self.random(mc_samples, seed=seed)
        montecarlo.check_confidence(confidence)
        limit = montecarlo.sample_limit(
            mc_samples,
            tolerance,
            max_samples,
            antithetic,
            ("mc_samples", "max_samples"),
        )
        jobs = None if n_jobs is None else montecarlo.jobs(n_jobs)

        def more(values: np.ndarray) -> int:
            return montecarlo.more_samples(
                values,
                mc_samples,
                tolerance,
                confidence,
                limit,  # type: ignore[arg-type]
                antithetic,
                "MTTF",
                "max_samples",
            )

        stop = None if limit is None else more
        return self._simulate_lifetimes(
            mc_samples, seed, antithetic, jobs, stop
        )

    def compare(
        self,
        other: "NonRepairableRBD",
        mc_samples: int = 100_000,
        seed=None,
        *,
        confidence: float = 0.95,
        method: Optional[str] = None,
    ) -> ConfidenceInterval:
        """How much longer (or shorter) this system's mean time to failure
        is than ``other``'s: exactly where both MTTFs are worked out
        exactly, and otherwise by simulation with common random numbers.

        By default, where ``mean`` works out both systems' MTTFs (exactly
        or numerically), the difference is theirs, with no error
        (``method="exact"`` in the result), and nothing is simulated,
        as ``mean`` is exact by default. ``method="simulate"``
        simulates it whatever.

        Simulated, both systems' lifetimes are drawn ``mc_samples`` times,
        and in each sample a component with the same name in both draws the
        same random numbers in both: the same lifetime where its model is
        the same, and a matching one (the same quantile of its own model)
        where it is not. The differences between the two systems' lifetimes
        then come from how the systems differ, not from chance, so their
        mean is a more precise estimate of the difference in MTTF than the
        difference of two independent estimates of the same size (the more
        the systems share, the more precise). The reliabilities themselves
        need no simulation: compare ``sf`` for those.

        Parameters
        ----------
        other : NonRepairableRBD
            The system to compare with.
        mc_samples : int, optional
            Simulated, the number of lifetimes of each system, by default
            100_000. An exact difference simulates nothing.
        seed : int, optional
            Simulated, the seed for a reproducible comparison, by default
            None.
        confidence : float, optional
            The confidence level of the interval, by default 0.95.
        method : str, optional
            None (the default): the exact difference where ``mean`` works
            out both MTTFs, else simulated. ``"exact"``: the exact
            difference, refused where a ``mean`` is. ``"simulate"``: the
            simulated difference, whatever.

        Returns
        -------
        ConfidenceInterval
            The difference in MTTF (this system's minus ``other``'s): exact
            (``method="exact"``), or the mean difference of the simulated
            lifetimes (``"simulated"``), with its standard error and a
            normal confidence interval (not clipped: the difference may be
            negative). Common-cause groups that split a probability are
            left out, as by ``random``; a group splitting the failure rate
            draws each member's own causes from the member's own random
            numbers, and each shared cause from its own.

        Raises
        ------
        ValueError
            If ``mc_samples``, ``confidence`` or ``method`` is invalid.
        NotImplementedError
            Simulated, if a node's draws cannot be replayed from uniforms (a
            node model sampled its own way, whose random numbers the two
            systems would not share); with ``method="exact"``, as for
            ``mean``.

        Examples
        --------
        A third unit in parallel with two:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> def parallel(n):
        ...     names = [f"u{i}" for i in range(n)]
        ...     edges = [("s", u) for u in names] + [(u, "t") for u in names]
        ...     return NonRepairableRBD(edges, {u: unit for u in names})
        >>> gain = parallel(3).compare(parallel(2))
        >>> round(gain.estimate, 2), gain.method
        (14.46, 'exact')

        The integral of the difference in reliability. Simulated with
        common random numbers:

        >>> gain = parallel(3).compare(
        ...     parallel(2), mc_samples=20_000, seed=0, method="simulate"
        ... )
        >>> round(gain.estimate, 1), round(gain.standard_error, 2)
        (14.8, 0.21)

        Two independent estimates from 20_000 lifetimes each would give it
        with a standard error of about 0.42.
        """
        _paired.check(method, mc_samples, confidence)
        _paired.same_kind(
            self,
            other,
            "convert a fault tree with to_rbd() or FaultTree.from_rbd() "
            "to compare it with a diagram",
        )
        if method != "simulate":
            try:
                exact = float(self._exact_mean() - other._exact_mean())
            except (NotImplementedError, ValueError):
                if method == "exact":
                    raise
            else:
                return _paired.exact(exact, confidence)
        key = _paired.key(seed)
        differences = self._keyed_lifetimes(
            mc_samples, key
        ) - other._keyed_lifetimes(mc_samples, key)
        return _paired.simulated(differences, confidence)

    def _keyed_lifetimes(self, n: int, key: int) -> np.ndarray:
        """``n`` lifetimes in which each component draws its uniforms from
        streams of its own, keyed by ``key``, its name and the uniform's
        place in its draw (common random numbers, see ``compare``)."""
        self._require_replayable()

        def stream(label: str, j: int) -> np.ndarray:
            return _paired.uniforms(key, label, j, n)

        lifetimes = {}
        for drawn in self._draw_order():
            if isinstance(drawn, CCFGroup):
                # A member's own causes draw from its own stream, as an
                # ungrouped component does, and each shared cause from one
                # named by the members it fails.
                sampler = cast(RowSampler, self._group_sampler(drawn))
                _, causes = drawn.model._causes(drawn.members)
                names = [repr(member) for member in drawn.members] + [
                    "common cause "
                    + repr([m for m in drawn.members if m in struck])
                    for struck, c in causes
                    if c > 0.0
                ]
                u = np.column_stack([stream(name, 0) for name in names])
                lives = sampler.draw(u)
                for i, member in enumerate(drawn.members):
                    lifetimes[member] = lives[:, i]
                continue
            sampler = cast(RowSampler, row_sampler(self.reliabilities[drawn]))
            u = np.empty((n, sampler.width))
            for j in range(sampler.width):
                u[:, j] = stream(repr(drawn), j)
            lifetimes[drawn] = sampler.draw(u)
        out = np.array(
            self._decomposition().lifetime(lifetimes, n), dtype=float
        )
        for lifetime in lifetimes.values():
            out[np.isnan(lifetime)] = np.nan
        _check_lifetimes(out)
        return out

    def time_to_reliability(
        self,
        target,
        upper_bound: Optional[float] = None,
        *,
        state: Optional[Dict[Hashable, NodeState]] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ):
        """Time at which the system reliability falls to ``target``.

        Solves ``R(t) = target`` for ``t >= 0`` (the inverse of
        [`sf`][repyability.NonRepairableRBD.sf], so it honours common-cause
        groups). System reliability is non-increasing in time, so the
        crossing is bracketed between 0 and an upper bound and found with
        Brent's method (``scipy.optimize.brentq``). Unless ``upper_bound``
        is given, the bound is found by doubling from ``t = 1``.

        Parameters
        ----------
        target : float or array_like
            The reliability level to solve for, in (0, 1), or several.
        upper_bound : float, optional
            An upper bound for the search, at which the reliability must be
            below ``target``; found automatically (by doubling) if None.
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}`` (or ``{node: age}``), the current state
            of some or all of the nodes: the time is then from now, as
            ``remaining_life`` gives it. By default None: every node new.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working, as for ``sf``, by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed, as for ``sf``, by default none.
        method : str, optional
            As for ``sf``.

        Returns
        -------
        float or numpy.ndarray
            The time at which ``R(t) == target``: an array of one for each
            target, if several are given.

        Raises
        ------
        ValueError
            If ``target`` is not in (0, 1); if the RBD is fixed-probability
            (reliability is constant in time); if ``target`` exceeds the
            system reliability at ``t = 0`` (so it is never reached); if no
            upper bound is found (after 1000 doublings); or if the
            reliability at ``upper_bound`` is still above ``target``. Also
            as for ``sf``, or ``sf_given_state`` with a ``state``.
        NotImplementedError
            As for ``sf``, or ``sf_given_state`` with a ``state``.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(rbd.time_to_reliability(0.9), 2)
        32.46
        """
        self._require_time_varying()
        now = self._from_now(state, working_nodes, broken_nodes, method)
        return now.time_to(target, upper_bound)

    def qf(
        self,
        p,
        *,
        state: Optional[Dict[Hashable, NodeState]] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "p",
    ):
        """The time by which a share ``p`` of systems have failed: the
        inverse of [`ff`][repyability.NonRepairableRBD.ff], for each ``p``
        in [0, 1], so a diagram can be a unit's life.

        Each time is found to near machine precision in both tails: a
        share up to a half solves ``ff(t) = p`` and a larger one ``sf(t) =
        1 - p``, each on the logarithms of time and probability, by false
        position kept to a bracket (the Illinois rule) from a bracket
        doubled out from the median. A share no more than the chance of
        having failed at 0 gives 0, and 1 gives ``inf``.

        With a ``state`` it is the time from now, given each component's
        state: ``remaining_life(1 - p, state)``, a small share keeping its
        precision.

        Parameters
        ----------
        p : float or array_like
            The shares failed, each in [0, 1].
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}`` (or ``{node: age}``), the current state
            of some or all of the component nodes (see
            ``sf_given_state``). By default None: every node new.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working, as for ``sf``, by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed, as for ``sf``, by default none.
        method : str, optional
            As for ``sf``.

        Returns
        -------
        float or numpy.ndarray
            A time for each share (a float for a single one).

        Raises
        ------
        ValueError
            If ``p`` is not in [0, 1]; if the RBD is fixed-probability; if
            a share asked for never fails (a part of the system never
            does); or as for ``sf``, or ``sf_given_state`` with a
            ``state``.
        NotImplementedError
            As for ``sf``, or ``sf_given_state`` with a ``state``.

        Examples
        --------
        >>> import math
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> pair = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {n: surv.Exponential.from_params([0.01]) for n in "ab"},
        ... )
        >>> t = pair.qf(0.25)  # (1 - exp(-0.01 t))**2 = 0.25
        >>> round(t, 6), round(-100 * math.log(1 - 0.5), 6)
        (69.314718, 69.314718)

        From now, with one of them failed, only the other is left:

        >>> from repyability import NodeState
        >>> round(pair.qf(0.25, state={"a": NodeState(alive=False)}), 6)
        28.768207
        """
        self._require_time_varying()
        given = np.asarray(p, dtype=float)
        shares = np.atleast_1d(given).ravel()
        if not np.all((shares >= 0.0) & (shares <= 1.0)):
            raise ValueError(
                "qf takes shares failed in [0, 1] (a probability of "
                f"failing by the time); got {p!r}."
            )
        out = self._from_now(state, working_nodes, broken_nodes, method).qf(
            shares
        )
        return float(out[0]) if given.ndim == 0 else out.reshape(given.shape)

    def bx_life(self, x, **kwargs):
        """Bx life: the time by which ``x`` percent of systems have failed.

        The time at which ``R(t) = 1 - x / 100``, found with
        ``time_to_reliability(1 - x / 100)``. For example ``bx_life(10)``
        is the B10 life (10% failed, 90% reliability).

        Parameters
        ----------
        x : float or array_like
            The percentage failed (10 for the B10 life, not a fraction), in
            (0, 100), or several.
        **kwargs
            Keyword arguments of ``time_to_reliability`` (``upper_bound``,
            ``state``, ``working_nodes``, ``broken_nodes``, ``method``).

        Returns
        -------
        float or numpy.ndarray
            The time at which ``x`` percent of systems have failed (one for
            each ``x``, if several are given).

        Raises
        ------
        ValueError
            If ``x`` is not in (0, 100), or as for ``time_to_reliability``
            (e.g. for a fixed-probability RBD).
        NotImplementedError
            As for ``sf``.

        Examples
        --------
        The B10 life (10% failed) of a single Weibull component:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(rbd.bx_life(10), 2)
        32.46
        """
        x = real_array(x, "x")
        if not np.all((0.0 < x) & (x < 100.0)):
            raise ValueError("x must be a percentage in (0, 100).")
        return self.time_to_reliability(1.0 - x / 100.0, **kwargs)

    # -- Condition-based ("digital twin") evaluation -----------------------

    def _node_is_stateable(self, model) -> bool:
        """True if a single scalar age applies unambiguously to ``model``
        (see ``_stateable``)."""
        return _stateable(model)

    def _validate_state(self, state) -> dict:
        """A condition-based ``state`` mapping, validated, with a plain
        number taken as the node's age (``NodeState(age=...)``).

        Raises rather than silently ignoring bad input: a non-mapping, a value
        that is neither a :class:`NodeState` nor an age, the input/output
        node, an unknown node, or a node whose model is composite/dynamic.
        """
        if not isinstance(state, dict):
            raise TypeError(
                "state must be a dict of {node: NodeState} (or {node: age}), "
                f"got {type(state).__name__}."
            )
        state = {
            node: (
                NodeState(age=float(value))
                if isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                else value
            )
            for node, value in state.items()
        }
        valid = set(self.nodes)
        for node, node_state in state.items():
            if not isinstance(node_state, NodeState):
                raise TypeError(
                    f"state[{node!r}] must be a NodeState (or a number, its "
                    f"age), got {type(node_state).__name__}."
                )
            if node in self.in_or_out:
                which = "input" if node == self.input_node else "output"
                raise ValueError(
                    f"Cannot set state for the {which} node {node!r}."
                )
            if node not in valid:
                raise ValueError(
                    f"Unknown node {node!r} in state; it is not a node of "
                    "this RBD."
                )
            if not self._node_is_stateable(self.reliabilities[node]):
                raise ValueError(
                    "Condition-based evaluation supports only ordinary "
                    f"distribution components in this release; node {node!r} "
                    f"is a {type(self.reliabilities[node]).__name__}."
                )
            life = self.reliabilities[node]
            if node_state.alive and node_state.own_life:
                # Its own model, if given, stands in for the node's, and a
                # level is checked against the life it is of.
                life = unit_life(node, life, node_state)
            _check_joint_state(node, life, node_state)
        return state

    def _from_now(
        self,
        state=None,
        working_nodes=None,
        broken_nodes=None,
        method: str = "p",
        models: Optional[Dict[Any, Any]] = None,
        groups: Optional[list] = None,
    ) -> FromNow:
        """The system from now, given what is known of its components: its
        reliability, its probability of failing and its mean life (see
        ``_from_now.FromNow``).

        Each component has what is left of its life in its ``state``
        (``_from_now.LifeLeft``; new if the state leaves it out, or is
        None), or is held working or failed for good (``working_nodes``,
        ``broken_nodes``). ``models`` and ``groups`` stand in for the
        diagram's own (as a draw of uncertain ones does)."""
        working, broken = self._held_nodes(working_nodes, broken_nodes)
        self._require_ccf_free(working, broken, self.ccf_groups)
        models = self.reliabilities if models is None else models
        lives = dict(models)
        if state is not None:
            state = self._validate_state(state)
            self._require_ccf_states(state)
            for node, node_state in state.items():
                if node in working or node in broken:
                    raise ValueError(
                        f"Node {node!r} is given both a state and in "
                        "working_nodes or broken_nodes: give the one that "
                        "is known (a state is where it is now, and it goes "
                        "on ageing; a node held working never fails)."
                    )
                lives[node] = (
                    LifeLeft(node, models[node], node_state)
                    if node_state.alive
                    else PerfectUnreliability
                )
        lives.update(dict.fromkeys(working, PerfectReliability))
        lives.update(dict.fromkeys(broken, PerfectUnreliability))
        return FromNow(self, models, lives, groups, method)

    @check_x
    def sf_given_state(
        self,
        x: Optional[ArrayLike] = None,
        state: Optional[Dict[Hashable, NodeState]] = None,
        method: str = "p",
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> Union[float, np.ndarray]:
        """System reliability over the next ``x``, given each node's state.

        The condition-based ("digital twin") generalisation of
        [`sf`][repyability.NonRepairableRBD.sf]: instead of assuming every
        component is new, each component conditions on its own current
        [`NodeState`][repyability.NodeState] (e.g. streamed from sensors),
        and the conditioned node reliabilities are propagated exactly
        through the system:

            R_i(x | X_i)     = R_i(X_i + x) / R_i(X_i)
            R_sys(x | state) = system reliability from the R_i(x | X_i)

        A node that is alive at age ``X_i`` contributes ``R_i(x | X_i)``
        (0 where ``R_i(X_i)`` is 0), a failed node (``alive=False``)
        contributes 0, and a node left out of ``state`` contributes its
        ordinary reliability ``R_i(x)``, as if new. A node called on now
        that may not start (a ``start_probability`` below 1) contributes
        ``start_probability * R_i(x | X_i)``. A state's ``model``
        takes the place of ``R_i`` for the unit, and a measured ``level``
        of a degradation process makes its reliability the first passage
        from that level (see [`NodeState`][repyability.NodeState]).

        Parameters
        ----------
        x : array_like, optional
            The further duration/s at which reliability is evaluated
            (measured from *now*, so ``x = 0`` is the present). May be
            omitted only for a fixed-probability RBD.
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}``, the current state of some or all of the
            component nodes. By default empty, which reproduces ``sf(x)``.
        method : str, optional
            ``"p"`` or ``"paths"`` (the default) works out the probability
            that the system works, ``"c"`` or ``"cuts"`` that it fails (and
            returns its complement); both are exact.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working for good, as for ``sf``, by default
            none: any node, a standby, load-sharing, repeated or nested one
            included, but not one given a state.
        broken_nodes : Collection[Hashable], optional
            Nodes that have failed, likewise, by default none.

        Returns
        -------
        float or numpy.ndarray
            System reliability given the state: a float for scalar ``x``, an
            array for array ``x``.

        Raises
        ------
        TypeError
            If ``state`` is not a dict, or one of its values is neither a
            ``NodeState`` nor a number (the node's age).
        ValueError
            If ``x`` is omitted for a time-varying RBD, or ``state`` names
            the input or output node, an unknown node (including a repeated
            node), a node held working or failed too, or a node whose model
            is a standby, load-sharing or repeated node or a nested RBD.
        NotImplementedError
            If the RBD has a common-cause (CCF) group that splits a
            probability, or one whose members are not given one state
            (alive, at one age, and sure to start): a group splitting the
            failure rate is taken at its members' common age.

        Notes
        -----
        Only lifetime (time-varying) distributions age. A fixed-probability
        component stated alive contributes reliability 1 going forward (its
        per-demand uncertainty is resolved by observing it alive), whereas
        left out of ``state`` it contributes its fixed probability.
        Composite / dynamic nodes (standby, load-sharing, repeated, nested
        RBD) are not supported here in this release: they may be left out
        of ``state`` (and are then unconditioned) but raise if given a
        state. One that has failed is given in ``broken_nodes``.

        Examples
        --------
        A component 40 hours into life is less reliable over the next 50 than
        a new one would be:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, NodeState
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(rbd.sf_given_state(50, {"c": NodeState(age=40)}), 4)
        0.522
        """
        if state is None:
            state = {}
        now = self._from_now(state, working_nodes, broken_nodes, method)
        return now.sf(x)

    def remaining_life(
        self,
        target,
        state: Optional[Dict[Hashable, NodeState]] = None,
        upper_bound: Optional[float] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ):
        """Remaining useful life: the time until reliability falls to target.

        The condition-based analogue of ``time_to_reliability``: it solves
        ``sf_given_state(t, state) == target`` for ``t``, by the same
        bracketing and Brent's method. Because
        [`sf_given_state`][repyability.NonRepairableRBD.sf_given_state] is
        measured from now, the result is the time *remaining* from the
        current state. ``remaining_life(1 - x / 100, state)`` is the
        conditional Bx life; ``mean_residual_life(state)`` is the mean
        remaining life.

        Parameters
        ----------
        target : float or array_like
            The system reliability level to solve for, in (0, 1), or
            several.
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}``, the current state of some or all of the
            component nodes (see ``sf_given_state``). By default empty (all
            nodes new).
        upper_bound : float, optional
            An upper bound for the search, at which the reliability must be
            below ``target``; found automatically (by doubling) if None.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working for good, as for ``sf``, by default
            none: any node, a standby, load-sharing, repeated or nested one
            included, but not one given a state.
        broken_nodes : Collection[Hashable], optional
            Nodes that have failed, likewise, by default none.

        Returns
        -------
        float or numpy.ndarray
            The remaining time until ``R_sys(t | state) == target`` (one
            for each target, if several are given).

        Raises
        ------
        ValueError
            If ``target`` is not in (0, 1); if the RBD is fixed-probability;
            if ``target`` exceeds the current system reliability
            ``R_sys(0 | state)`` (e.g. because the state has already failed
            the system); if no upper bound is found; if the reliability at
            ``upper_bound`` is still above ``target``; or if ``state`` is
            invalid (as for ``sf_given_state``).
        TypeError
            If ``state`` is not a dict of ``NodeState`` values (or numbers,
            the nodes' ages).
        NotImplementedError
            As for ``sf_given_state`` (common-cause groups it cannot
            take).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, NodeState
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(rbd.remaining_life(0.9, {"c": NodeState(age=40)}), 2)
        11.51
        """
        if isinstance(target, dict):
            raise TypeError(
                "remaining_life's first argument is the reliability target, a "
                "number in (0, 1), and the states come second: "
                "remaining_life(0.9, state) or remaining_life(0.9, "
                "state=state)."
            )
        targets = np.ravel(np.asarray(target, dtype=object))
        if not targets.size or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0.0 < float(value) < 1.0
            for value in targets
        ):
            raise ValueError(
                "target is the reliability to fall to, a number strictly "
                f"between 0 and 1 (or several), got {target!r}."
            )
        if state is None:
            state = {}
        now = self._from_now(state, working_nodes, broken_nodes)
        self._require_time_varying()
        return now.time_to(target, upper_bound)

    def mean_residual_life(
        self,
        state: Optional[Dict[Hashable, NodeState]] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> float:
        """The mean remaining life: the expected time from now until the
        system fails, given its components' current states.

        ``remaining_life`` gives the time until the reliability given the
        state falls to a target, a percentile of the remaining life; this
        is its mean, the area under
        [`sf_given_state`][repyability.NonRepairableRBD.sf_given_state]
        from now, by quadrature (to about 1e-10), as ``mean`` integrates
        ``sf``. With every node new it is ``mean()``.

        Parameters
        ----------
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}``, the current state of some or all of the
            component nodes (see ``sf_given_state``). By default empty (all
            nodes new).
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working for good, as for ``sf``, by default
            none: any node, a standby, load-sharing, repeated or nested one
            included, but not one given a state.
        broken_nodes : Collection[Hashable], optional
            Nodes that have failed, likewise, by default none.

        Returns
        -------
        float
            The mean remaining life: ``inf`` if some systems never fail.

        Raises
        ------
        TypeError
            As for ``sf_given_state``: ``state`` is not a dict of
            ``NodeState`` values (or numbers, the nodes' ages).
        ValueError
            If the RBD is fixed-probability (its reliability does not
            change with time), or as for ``sf_given_state``.
        NotImplementedError
            As for ``sf_given_state`` (common-cause groups it cannot
            take).

        Examples
        --------
        A Weibull unit with a mean life of 88.6 has 59.4 more to go on
        average at age 40:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, NodeState
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> round(rbd.mean_residual_life(), 2)
        88.62
        >>> round(rbd.mean_residual_life({"c": NodeState(age=40)}), 2)
        59.45
        """
        if state is None:
            state = {}
        return self._exact_mean(
            state=state,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
        )

    @leaves_out_junctions
    def importances_given_state(
        self,
        x: Optional[ArrayLike] = None,
        state: Optional[Dict[Hashable, NodeState]] = None,
        kind: str = "failure",
    ) -> Dict[str, Dict[Any, Union[float, np.ndarray]]]:
        """Birnbaum and criticality importance given each node's state.

        Shows how each component's importance over a forward horizon ``x``
        shifts once the current wear on every component is accounted for.
        The Birnbaum and criticality importance measures are evaluated at
        the conditioned node reliabilities ``R_i(x | X_i)`` (see
        [`sf_given_state`][repyability.NonRepairableRBD.sf_given_state])
        rather than at the as-new reliabilities, so the rankings reflect
        the current state. With ``F = 1 - R``:

            birnbaum_i    = R_sys(x | state, i working)
                            - R_sys(x | state, i failed)
            criticality_i = birnbaum_i * F_i(x | X_i) / F_sys(x | state)

        the failure-oriented criticality: the share of the system failures
        over the horizon that node ``i`` accounts for. ``kind="success"``
        gives the success-oriented form,
        ``birnbaum_i * R_i(x | X_i) / R_sys(x | state)``, instead. These
        are the conventions of ``birnbaum_importance`` and
        ``criticality_importance``, applied to the system as it is now. A
        failed node's success-oriented criticality is 0.

        Parameters
        ----------
        x : array_like, optional
            The forward horizon/s over which importance is evaluated (from
            now). May be omitted only for a fixed-probability RBD.
        state : dict[Hashable, NodeState], optional
            ``{node: NodeState}``, the current state of some or all of the
            component nodes (see ``sf_given_state``). By default empty (all
            nodes new).
        kind : str, optional
            The criticality's form: ``"failure"`` (the default) or
            ``"success"``, as for ``criticality_importance``.

        Returns
        -------
        dict[str, dict[Any, float | numpy.ndarray]]
            ``{"birnbaum": {node: value}, "criticality": {node: value}}``
            over the component nodes. Values are floats for scalar ``x``
            and arrays for array ``x``.

        Raises
        ------
        TypeError
            If ``state`` is not a dict of ``NodeState`` values.
        ValueError
            If ``x`` is omitted for a time-varying RBD, ``state`` is
            invalid (as for ``sf_given_state``), or ``kind`` is neither
            ``"failure"`` nor ``"success"``.
        NotImplementedError
            As for ``sf_given_state`` (common-cause groups it cannot
            take).

        Examples
        --------
        Two identical units in parallel, one of them 60 hours old: over
        the next 20 hours the system now depends more on the new unit:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD, NodeState
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> rbd = NonRepairableRBD(
        ...     [("s", "old"), ("s", "new"), ("old", "t"), ("new", "t")],
        ...     {"old": unit, "new": unit},
        ... )
        >>> imp = rbd.importances_given_state(20, {"old": NodeState(age=60)})
        >>> {k: round(v, 4) for k, v in sorted(imp["birnbaum"].items())}
        {'new': 0.2442, 'old': 0.0392}
        """
        if state is None:
            state = {}
        if x is None:
            if self.is_fixed:
                x = 1.0
            else:
                raise ValueError(
                    "x is required: this RBD is time-varying (at least one "
                    "node model's probability depends on time)."
                )
        scalar_in = np.ndim(x) == 0
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        node_probabilities = self._from_now(state).probabilities(x_arr)
        if self.ccf_groups:
            one_of("kind", kind, ("failure", "success"))
            failures = {
                node: 1.0 - np.asarray(value, dtype=float)
                for node, value in node_probabilities.items()
            }
            birnbaum: Dict[Any, Any]
            criticality: Dict[Any, Any]
            birnbaum, criticality = (
                self._ccf_measure_at(
                    measure, node_probabilities, failures, set(), set(), kind
                )
                for measure in ("birnbaum", "criticality")
            )
        else:
            birnbaum = super()._birnbaum_importance(node_probabilities)
            criticality = super()._criticality_importance(
                node_probabilities, kind
            )

        def _squeeze(measure):
            return {
                node: (
                    float(np.asarray(value).reshape(-1)[0])
                    if scalar_in
                    else np.asarray(value)
                )
                for node, value in measure.items()
            }

        return {
            "birnbaum": _squeeze(birnbaum),
            "criticality": _squeeze(criticality),
        }

    def importances(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        simulate: bool = False,
    ) -> ImportanceTable:
        """Every importance measure in one table.

        Calls each importance method of this model in turn (Birnbaum,
        improvement potential, risk achievement and reduction worth,
        criticality, Fussell-Vesely, differential, joint, Barlow-Proschan
        and structural, those the model has) with the arguments given, and
        gathers what they return. Each entry of ``measures`` is exactly
        the method's own result; nothing is computed a second way. A
        measure this model cannot work out is named under ``refused`` with
        the reason its method gives (as
        [`analysis_routes`][repyability.NonRepairableRBD.analysis_routes]
        has it), and a measure only a simulation gives is listed there as
        simulated unless ``simulate=True``.

        Parameters
        ----------
        x : array_like, optional
            The time/s, as for each measure. May be left out only for a
            diagram of fixed probabilities.
        working_nodes : Collection[Hashable], optional
            Nodes conditioned on as working, as for each measure.
        broken_nodes : Collection[Hashable], optional
            Nodes conditioned on as failed, as for each measure.
        simulate : bool, optional
            Whether to run the measures that are simulated. By default
            False: they are listed under ``refused`` with ``"simulated:
            pass simulate=True"``.

        Returns
        -------
        ImportanceTable
            [`ImportanceTable`][repyability.ImportanceTable]: ``measures``
            (``{method name: {component: value}}``), ``refused``
            (``{method name: reason}``) and ``rows()``, one plain dict
            per component for a table. The joint importance, which is per
            pair, is in ``measures`` and not in ``rows()``.

        Raises
        ------
        NotImplementedError
            If no measure can be worked out here; the message gives each
            one's reason.
        ValueError
            If ``simulate`` is not a bool.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> unit = surv.Exponential.from_params([0.01])
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": unit, "b": unit},
        ... )
        >>> table = rbd.importances(50)
        >>> [round(table.measures["birnbaum_importance"][n], 4)
        ...  for n in ("a", "b")]
        [0.3935, 0.3935]
        >>> [row["component"] for row in table.rows()]
        ['a', 'b']
        """
        from repyability.rbd import _importances

        given = {"working_nodes": working_nodes, "broken_nodes": broken_nodes}
        calls = {
            name: (lambda name: lambda: getattr(self, name)(x, **given))(name)
            for name in _importances.MEASURES
            if name not in ("structural_importance",)
        }
        calls["structural_importance"] = lambda: self.structural_importance(
            **given
        )
        return _importances.table(self, calls, simulate)

    def node_mttf(self) -> dict[Any, float]:
        """Mean time to failure (MTTF) of each component node.

        Each node's MTTF comes from its own model, without simulating:

        - a nested ``NonRepairableRBD`` or a
          [`RepeatedNode`][repyability.RepeatedNode]: the area under its
          reliability (see [`mean`][repyability.NonRepairableRBD.mean]);
        - a [`StandbyModel`][repyability.StandbyModel] or
          [`LoadSharingModel`][repyability.LoadSharingModel]: its
          ``mean()``, exact where it has a closed form or convolution, and
          otherwise the mean of the lifetimes simulated when it was built,
          which its reliability is fitted to;
        - a fixed-probability node: 0.0, as it has no time dimension;
        - any other model: its own ``mean()``, e.g. the exact mean of a
          surpyval distribution, except that a limited-failure-population
          model's is infinite: some of its units never fail. (surpyval's
          ``mean()`` of one is the *defective* mean, its failing units' mean
          weighted by their fraction.)

        Common-cause groups do not affect a node's own MTTF. A junction (a
        node given [`PerfectReliability`][repyability.PerfectReliability],
        such as a k-out-of-n vote point) never fails and is left out, as
        from the importance measures.

        Returns
        -------
        dict[Any, float]
            ``{node: MTTF}`` over the component nodes (not the input or
            output node, nor a junction).

        Raises
        ------
        AttributeError
            If a node's model has no ``mean()`` method.
        NotImplementedError
            If a nested RBD has common-cause groups that split a
            probability (see ``mean``).

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {
        ...         "a": surv.Exponential.from_params([0.01]),
        ...         "b": surv.FixedEventProbability.from_params(0.1),
        ...     },
        ... )
        >>> {k: round(v, 2) for k, v in sorted(rbd.node_mttf().items())}
        {'a': 100.0, 'b': 0.0}
        """
        out: dict[Any, float] = {}
        junctions = self._junctions()
        for node in self.nodes:
            if node in junctions:
                continue  # never fails: no component (#228)
            model = self.reliabilities[node]
            if isinstance(
                model,
                (
                    StandbyModel,
                    LoadSharingModel,
                    NonRepairableRBD,
                    RepeatedNode,
                ),
            ):
                out[node] = float(np.ravel(model.mean())[0])
            elif is_fixed_probability(model):
                out[node] = 0.0
            else:
                out[node] = model_mean(model)
        return out

    # Importance measures
    # https://www.ntnu.edu/documents/624876/1277590549/chapt05.pdf/82cd565f-fa2f-43e4-a81a-095d95d39272
    @leaves_out_junctions
    @check_x
    def birnbaum_importance(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> dict[Any, Union[float, np.ndarray]]:
        """Birnbaum importance of each node at time/s ``x``.

        In the guide's Greeks it is *delta*: how far the system moves with each
        node (see [Sensitivities: the Greeks](../guide/greeks.md)).

        ``B_i = R_sys(i working) - R_sys(i failed)``: the rate at which the
        system reliability changes with node ``i``'s reliability, which is
        also the probability that node ``i`` is critical (the system works
        if ``i`` works and fails if ``i`` fails). It does not depend on node
        ``i``'s own reliability. Exact; it assumes independent nodes. It is
        worked out for every node at once, as the derivative of the system
        reliability: a sum of products of the nodes' reliabilities and
        probabilities of failing (their models' ``sf`` and ``ff``), so a
        small one keeps its full relative precision, where the difference
        above would cancel in a reliable system.

        With common-cause groups, a member's state says something of the
        others', so its ``R_sys(i working)`` and ``R_sys(i failed)`` are
        the system's reliability *given* that it works and that it has
        failed: sums over the groups' shock outcomes, each weighted by the
        member's chance of that state under it. A node outside the groups
        is held working and failed, as without them. The other measures
        are built on the same two values, and ``beta = 0`` gives them as
        without the group.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: importance}`` over the component nodes: floats for
            scalar ``x``, arrays for array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD, or a working/broken
            node is invalid (as for ``sf``).
        NotImplementedError
            If a common-cause group's member is held working or broken.

        Examples
        --------
        In a two-component parallel system each node's Birnbaum importance is
        the probability the *other* node has failed:

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {
        ...         "a": FixedEventProbability.from_params(0.1),
        ...         "b": FixedEventProbability.from_params(0.1),
        ...     },
        ... )
        >>> bi = rbd.birnbaum_importance()
        >>> {k: round(v, 4) for k, v in sorted(bi.items())}
        {'a': 0.1, 'b': 0.1}

        Once ``"b"`` has failed, the system depends entirely on ``"a"``:

        >>> bi = rbd.birnbaum_importance(broken_nodes=["b"])
        >>> {k: round(v, 4) for k, v in sorted(bi.items())}
        {'a': 1.0, 'b': 0.1}
        """
        if self.ccf_groups:
            return self._ccf_measure(
                "birnbaum", x, working_nodes, broken_nodes
            )
        return self._birnbaum_from(x, None, working_nodes, broken_nodes)

    @leaves_out_junctions
    @check_x
    def _birnbaum_from(
        self, x, own: Optional[tuple], working_nodes, broken_nodes
    ) -> dict[Any, Union[float, np.ndarray]]:
        """``birnbaum_importance`` of independent nodes, from their own
        reliabilities and probabilities of failing at ``x`` where they are
        given (``own``, see ``_importance_inputs``)."""
        node_probabilities, node_failures = self._importance_inputs(
            x, working_nodes, broken_nodes, own
        )
        return cast(
            Dict[Any, Union[float, np.ndarray]],
            super()._birnbaum_importance(
                node_probabilities, node_failures=node_failures
            ),
        )

    @leaves_out_junctions
    @check_x
    def improvement_potential(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> dict[Any, Union[float, np.ndarray]]:
        """Improvement potential of each node at time/s ``x``.

        ``IP_i = R_sys(i working) - R_sys``: how much the system reliability
        would rise if node ``i`` were made perfect. It equals
        ``B_i * (1 - R_i)``, with ``B_i`` the Birnbaum importance, and is
        worked out as that product (with ``1 - R_i`` from the node's model's
        ``ff``), so a small one keeps its precision. Exact; it assumes
        independent nodes.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: improvement potential}`` over the component nodes:
            floats for scalar ``x``, arrays for array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD, or a working/broken
            node is invalid (as for ``sf``).
        NotImplementedError
            If a common-cause group's member is held working or broken.

        Examples
        --------
        Two pumps in parallel (each failing with probability 0.1) feeding a
        valve in series (0.05): a perfect valve gains the most.

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": FixedEventProbability.from_params(0.1),
        ...         "p2": FixedEventProbability.from_params(0.1),
        ...         "v": FixedEventProbability.from_params(0.05),
        ...     },
        ... )
        >>> ip = rbd.improvement_potential()
        >>> {k: round(v, 4) for k, v in sorted(ip.items())}
        {'p1': 0.0095, 'p2': 0.0095, 'v': 0.0495}
        """
        if self.ccf_groups:
            return self._ccf_measure(
                "improvement", x, working_nodes, broken_nodes
            )
        node_probabilities, node_failures = self._importance_inputs(
            x, working_nodes, broken_nodes
        )
        return cast(
            Dict[Any, Union[float, np.ndarray]],
            super()._improvement_potential(
                node_probabilities, node_failures=node_failures
            ),
        )

    @leaves_out_junctions
    @check_x
    def risk_achievement_worth(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> dict[Any, Union[float, np.ndarray]]:
        """Risk achievement worth (RAW) of each node at time/s ``x``.

        ``RAW_i = (1 - R_sys(i failed)) / (1 - R_sys)``, per Modarres &
        Kaminskiy: the factor by which the system unreliability would grow
        if node ``i`` were failed. It is at least 1. Where the system
        unreliability is 0 the division gives inf or nan, with a numpy
        RuntimeWarning. Exact; it assumes independent nodes.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: RAW}`` over the component nodes: floats for scalar
            ``x``, arrays for array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD, or a working/broken
            node is invalid (as for ``sf``).
        NotImplementedError
            If a common-cause group's member is held working or broken.

        Examples
        --------
        Two pumps in parallel (each failing with probability 0.1) feeding a
        valve in series (0.05): a failed valve fails the system outright.

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": FixedEventProbability.from_params(0.1),
        ...         "p2": FixedEventProbability.from_params(0.1),
        ...         "v": FixedEventProbability.from_params(0.05),
        ...     },
        ... )
        >>> raw = rbd.risk_achievement_worth()
        >>> {k: round(v, 4) for k, v in sorted(raw.items())}
        {'p1': 2.437, 'p2': 2.437, 'v': 16.8067}
        """
        if self.ccf_groups:
            return self._ccf_measure("raw", x, working_nodes, broken_nodes)
        node_probabilities, node_failures = self._importance_inputs(
            x, working_nodes, broken_nodes
        )
        return cast(
            Dict[Any, Union[float, np.ndarray]],
            super()._risk_achievement_worth(
                node_probabilities, node_failures=node_failures
            ),
        )

    @leaves_out_junctions
    @check_x
    def risk_reduction_worth(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> dict[Any, Union[float, np.ndarray]]:
        """Risk reduction worth (RRW) of each node at time/s ``x``.

        ``RRW_i = (1 - R_sys) / (1 - R_sys(i working))``, per Modarres &
        Kaminskiy: the factor by which the system unreliability would
        shrink if node ``i`` were made perfect. It is at least 1, and inf
        (with a numpy RuntimeWarning) where a perfect node ``i`` makes the
        system perfect, e.g. a node that alone forms a path. Exact; it
        assumes independent nodes.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: RRW}`` over the component nodes: floats for scalar
            ``x``, arrays for array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD, or a working/broken
            node is invalid (as for ``sf``).
        NotImplementedError
            If a common-cause group's member is held working or broken.

        Examples
        --------
        Two pumps in parallel (each failing with probability 0.1) feeding a
        valve in series (0.05):

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": FixedEventProbability.from_params(0.1),
        ...         "p2": FixedEventProbability.from_params(0.1),
        ...         "v": FixedEventProbability.from_params(0.05),
        ...     },
        ... )
        >>> rrw = rbd.risk_reduction_worth()
        >>> {k: round(v, 4) for k, v in sorted(rrw.items())}
        {'p1': 1.19, 'p2': 1.19, 'v': 5.95}
        """
        if self.ccf_groups:
            return self._ccf_measure("rrw", x, working_nodes, broken_nodes)
        node_probabilities, node_failures = self._importance_inputs(
            x, working_nodes, broken_nodes
        )
        return cast(
            Dict[Any, Union[float, np.ndarray]],
            super()._risk_reduction_worth(
                node_probabilities, node_failures=node_failures
            ),
        )

    @leaves_out_junctions
    @check_x
    def criticality_importance(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        kind: str = "failure",
    ) -> dict[Any, Union[float, np.ndarray]]:
        """Criticality importance of each node at time/s ``x``.

        With ``B_i`` the Birnbaum importance, ``R_i`` the node's reliability
        and ``R_sys`` the system's:

        - ``kind="failure"`` (the default) gives the failure-oriented form
          (Rausand & Høyland), ``CI_i = B_i * (1 - R_i) / (1 - R_sys)``:
          the probability that node ``i`` has failed and is critical, given
          that the system has failed -- the share of system failures that
          node ``i`` accounts for. It ranks nodes in series by how
          unreliable they are. It is computed from the node
          unreliabilities, through the minimal cut sets, so the system
          unreliability is not lost to cancellation in ``1 - R_sys``
          however reliable the system is. It is ``nan`` where the system
          cannot fail (e.g. at ``x = 0``).
        - ``kind="success"`` gives the success-oriented form,
          ``CI_i = B_i * R_i / R_sys``: the probability that node ``i`` is
          working and critical, given that the system works. It is 1 for
          every node in series with the rest of the system, however
          unreliable, so it cannot rank them. It is ``nan`` where the
          system cannot work.

        Exact; it assumes independent nodes.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.
        kind : str, optional
            ``"failure"`` (the default) or ``"success"``.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: criticality importance}`` over the component nodes:
            floats for scalar ``x``, arrays for array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD, a working/broken
            node is invalid (as for ``sf``), or ``kind`` is neither
            ``"failure"`` nor ``"success"``.
        NotImplementedError
            If a common-cause group's member is held working or broken.

        References
        ----------
        M. Rausand and A. Høyland, System Reliability Theory: Models,
        Statistical Methods, and Applications, 2nd edition, Wiley, 2004.

        Examples
        --------
        Two pumps in parallel (each failing with probability 0.1) feeding a
        valve in series (0.05): the valve accounts for 83% of the system's
        failures (the shares add to more than 1 here, as both pumps are
        critical in the same failures).

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": FixedEventProbability.from_params(0.1),
        ...         "p2": FixedEventProbability.from_params(0.1),
        ...         "v": FixedEventProbability.from_params(0.05),
        ...     },
        ... )
        >>> ci = rbd.criticality_importance()
        >>> {k: round(v, 4) for k, v in sorted(ci.items())}
        {'p1': 0.1597, 'p2': 0.1597, 'v': 0.8319}

        The success-oriented form gives the valve, like any node in series,
        exactly 1:

        >>> ci = rbd.criticality_importance(kind="success")
        >>> {k: round(v, 4) for k, v in sorted(ci.items())}
        {'p1': 0.0909, 'p2': 0.0909, 'v': 1.0}
        """
        if self.ccf_groups:
            return self._ccf_measure(
                "criticality", x, working_nodes, broken_nodes, kind=kind
            )
        node_probabilities, node_failures = self._importance_inputs(
            x, working_nodes, broken_nodes
        )
        return cast(
            Dict[Any, Union[float, np.ndarray]],
            super()._criticality_importance(
                node_probabilities, kind, node_failures=node_failures
            ),
        )

    @leaves_out_junctions
    @check_x
    def fussell_vesely(
        self,
        x: Optional[ArrayLike] = None,
        fv_type: str = "c",
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        method: str = "exact",
    ) -> dict[Any, Union[float, np.ndarray]]:
        """Fussell-Vesely importance of each node at time/s ``x``.

        With ``fv_type="c"`` (the default) this is the usual cut-set
        measure: the probability that a minimal cut set containing node
        ``i`` has failed (every node in it), given that the system has
        failed, the share of the system's failure probability that involves
        node ``i``:

            FV_i = P(some minimal cut set containing i has failed)
                   / (1 - R_sys)

        It is exact (``method="exact"``, the default), from the exact
        engine, and between 0 and 1. ``method="rare_event"`` gives the
        rare-event approximation that many PRA tools report, summing the
        probabilities of those cut sets instead of taking their union:

            FV_i = sum over minimal cut sets C containing i of
                   prod over j in C of (1 - R_j), divided by (1 - R_sys)

        The sum over-estimates the union, so it can exceed 1 when the
        failure probabilities are not small (up to 2 on a bridge whose
        system is near failure). Each ``1 - R`` is worked out in its own
        right (a node's from its model's ``ff``, the system's as
        [`ff`][repyability.NonRepairableRBD.ff] is), and so is the union, so
        small ones keep their precision.

        With ``fv_type="p"`` the minimal path sets take the place of the cut
        sets: the numerator is the probability that every member of some
        minimal path set containing ``i`` has failed (or, with
        ``"rare_event"``, the sum of those probabilities). This value is
        not bounded by 1: for a node in a parallel pair it is
        ``(1 - R_i) / (1 - R_sys)``.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        fv_type : str, optional
            ``"c"`` (the default) for the minimal cut sets and ``"p"`` for
            the minimal path sets.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.
        method : str, optional
            ``"exact"`` (the default): the probability of the union of the
            sets' failures; or ``"rare_event"``: the sum of their
            probabilities.

        Returns
        -------
        dict[Any, float | numpy.ndarray]
            ``{node: Fussell-Vesely importance}`` over the component nodes:
            floats for scalar ``x``, arrays for array ``x``.

        Raises
        ------
        ValueError
            If ``fv_type`` is not "c" or "p", ``method`` is not "exact" or
            "rare_event", ``x`` is omitted for a time-varying RBD, or a
            working/broken node is invalid (as for ``sf``).
        NotImplementedError
            If a common-cause group's member is held working or broken.

        Examples
        --------
        Two pumps in parallel (each failing with probability 0.1) feeding a
        valve in series (0.05): the valve alone is a cut set, and it
        contributes most of the system's failure probability.

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": FixedEventProbability.from_params(0.1),
        ...         "p2": FixedEventProbability.from_params(0.1),
        ...         "v": FixedEventProbability.from_params(0.05),
        ...     },
        ... )
        >>> fv = rbd.fussell_vesely()
        >>> {k: round(v, 4) for k, v in sorted(fv.items())}
        {'p1': 0.1681, 'p2': 0.1681, 'v': 0.8403}

        Here no two cut sets share a node, so the rare-event sum is the
        same. In a bridge they overlap, and once failures are likely the sum
        passes 1 while the exact share cannot:

        >>> F = FixedEventProbability.from_params
        >>> bridge = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"),
        ...      ("a", "d"), ("c", "d"), ("b", "e"), ("c", "e"),
        ...      ("d", "t"), ("e", "t")],
        ...     {node: F(0.8) for node in "abcde"},
        ... )
        >>> round(bridge.fussell_vesely()["a"], 4)
        0.8146
        >>> round(bridge.fussell_vesely(method="rare_event")["a"], 4)
        1.264
        """
        if self.ccf_groups:
            return self._ccf_measure(
                "fussell_vesely",
                x,
                working_nodes,
                broken_nodes,
                fv_type=fv_type,
                method=method,
            )
        node_probabilities, node_failures = self._importance_inputs(
            x, working_nodes, broken_nodes
        )
        return cast(
            Dict[Any, Union[float, np.ndarray]],
            super()._fussell_vesely(
                node_probabilities,
                fv_type,
                method,
                node_failures=node_failures,
            ),
        )

    def parameter_sensitivity(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        rel_step: float = 1e-5,
    ) -> Dict[Any, Dict[str, Union[float, np.ndarray]]]:
        """Sensitivity of system reliability to each node's parameters.

        In the guide's Greeks it is the levers' *deltas* (see [Sensitivities:
        the Greeks](../guide/greeks.md)).

        For node ``i`` with parameter ``theta``, the sensitivity at time/s
        ``x`` is

        ``d R_sys / d theta = B_i(x) * d sf_i(x; theta) / d theta``

        where ``B_i`` is the Birnbaum importance of node ``i`` (how much the
        system reliability moves per unit change in that node's reliability)
        and ``d sf_i / d theta`` is how much the node's reliability moves per
        unit change in the parameter. The parameter derivative is taken
        numerically by a central finite difference with step
        ``rel_step * |theta|`` (``rel_step`` if ``theta`` is 0), rebuilding
        the distribution with ``from_params``, so it applies to any
        parametric surpyval model without per-distribution formulae. If one
        perturbation is not a valid parameter value (e.g. a probability
        leaving [0, 1]) a one-sided difference is used; if neither is, the
        result is nan. It answers "which fitted parameter, if it were a
        little different, would move system reliability the most" -- e.g.
        to target data collection or to gauge the impact of estimation
        uncertainty.

        Only nodes with reconstructable surpyval distribution parameters
        are included, fixed-probability nodes among them (their parameter
        is the failure probability); ``levers()`` lists them, with their
        values and ranges, and ``with_levers`` builds the RBD with them
        moved. A regression node's levers are its covariates
        (``"covariate.<name>"``), at fixed covariates. Composite nodes
        (a nested RBD, a standby, load-sharing or repeated node, a
        regression node along a schedule) and the input and output nodes
        have no parameters to perturb and are omitted. A node forced via
        ``working_nodes``/``broken_nodes`` is pinned independently of its
        parameters, so its sensitivities are reported as zero.

        The members of a common-cause group carry one model, so its
        parameters are the group's: they are reported once, under the
        tuple of the group's members, each the derivative of the system
        reliability (with the groups, as ``sf`` works it out) as the
        parameter moves for every member at once. So are the parameters of
        the group's common-cause model, named ``"ccf_beta"`` (and for an
        [`MGL`][repyability.MGL] model ``"ccf_gamma"``, ``"ccf_delta"``,
        ..., and for an [`AlphaFactor`][repyability.AlphaFactor] model
        ``"ccf_alpha_2"``, ..., ``alpha_1`` being the remainder), by a
        central difference in each; a parameter at the edge of
        ``[0, 1]`` is differenced on its one side. Each difference is of
        the system's probability of failing where that is the smaller, so
        a small one keeps its precision.

        Parameters
        ----------
        x : array_like, optional
            Time/s as a number or an array. May be omitted only for a
            fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes to treat as working (reliability 1), by default none.
        broken_nodes : Collection[Hashable], optional
            Nodes to treat as failed (reliability 0), by default none.
        rel_step : float, optional
            Relative step used for the finite difference, by default ``1e-5``.

        Returns
        -------
        dict[Any, dict[str, float | numpy.ndarray]]
            ``{node: {parameter_name: sensitivity}}``, with surpyval's
            parameter names (e.g. ``"alpha"`` and ``"beta"`` for a Weibull;
            ``"param0"``, ``"param1"``, ... if it gives none), and a
            common-cause group's under the tuple of its members (see
            above). Sensitivities are floats for scalar ``x`` and arrays
            for array ``x``.

        Raises
        ------
        ValueError
            If ``x`` is omitted for a time-varying RBD, or a working/broken
            node is invalid (as for ``sf``).
        NotImplementedError
            If a common-cause group's member is held working or broken.

        Examples
        --------
        For a single exponential component ``R = exp(-rate * x)``, so
        ``dR/d rate = -x * exp(-rate * x)``, about -9.048 at ``x = 10``
        with rate 0.01:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Exponential.from_params([0.01])},
        ... )
        >>> sens = rbd.parameter_sensitivity(10)
        >>> {name: round(v, 3) for name, v in sens["c"].items()}
        {'failure_rate': -9.048}

        Two pumps in parallel, each failing with probability ``p = 0.05``,
        a fraction ``beta = 0.1`` of their failures shared. Their one
        model's ``p`` and the group's ``beta`` are reported together, as
        derivatives of the system reliability
        ``1 - beta p - (1 - beta p) ((1 - beta) p) ** 2``:

        >>> from surpyval import FixedEventProbability
        >>> from repyability import BetaFactor, CCFGroup
        >>> pump = FixedEventProbability.from_params(0.05)
        >>> pair = NonRepairableRBD(
        ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        ...     {"a": pump, "b": pump},
        ...     ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
        ... )
        >>> sens = pair.parameter_sensitivity()
        >>> {name: round(v, 4) for name, v in sens[("a", "b")].items()}
        {'p': -0.1804, 'ccf_beta': -0.0454}
        """
        if x is None:
            if self.is_fixed:
                x = 1.0
            else:
                raise ValueError(
                    "x is required: this RBD is time-varying (at least one "
                    "node model's probability depends on time)."
                )
        scalar_in = np.ndim(x) == 0
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))

        # Birnbaum importance validates the override sets and honours them.
        birnbaum = self.birnbaum_importance(x_arr, working_nodes, broken_nodes)
        forced_working = set(working_nodes or ())
        forced_broken = set(broken_nodes or ())
        forced = forced_working | forced_broken

        def _out(value) -> Union[float, np.ndarray]:
            arr = np.asarray(value, dtype=float)
            return float(arr.reshape(-1)[0]) if scalar_in else arr

        sensitivities: Dict[Any, Dict[str, Union[float, np.ndarray]]] = {}
        group_of = {m: g for g in self.ccf_groups for m in g.members}
        for node_name, model in self.reliabilities.items():
            if node_name in group_of:
                # A group's parameters, under its members together.
                group = group_of[node_name]
                if node_name == group.members[0]:
                    values = self._ccf_group_sensitivity(
                        group, x_arr, forced_working, forced_broken, rel_step
                    )
                    sensitivities[tuple(group.members)] = {
                        name: _out(value) for name, value in values.items()
                    }
                continue
            spec = lever_spec(model)
            if spec is None:
                # A composite node: no parameters to perturb.
                continue
            node_out: Dict[str, Union[float, np.ndarray]] = {}
            if node_name in forced:
                # Pinned regardless of its parameters -> zero sensitivity.
                zero = np.zeros_like(x_arr)
                for name in spec.names:
                    node_out[name] = _out(zero)
                sensitivities[node_name] = node_out
                continue
            b_i = np.asarray(birnbaum[node_name], dtype=float)
            for j, name in enumerate(spec.names):
                dsf = _dsf_dparam(spec, j, x_arr, rel_step)
                node_out[name] = _out(b_i * dsf)
            sensitivities[node_name] = node_out
        return sensitivities

    def levers(self) -> List[Lever]:
        """The parameters that ``parameter_sensitivity`` moves, in the order
        it reports them: each node's model's, by surpyval's names,
        and each common-cause group's under the tuple of its members (the
        parameters of the one model its members carry, then its own,
        ``"ccf_beta"``, ...).

        Each is a [`Lever`][repyability.Lever]: whose it is and its name, as
        ``parameter_sensitivity`` keys them, its value and the range of its
        values. Nothing is worked out, so a report can name the parameters
        and show their values without the sensitivities;
        [`with_levers`][repyability.NonRepairableRBD.with_levers] sets them.
        The levers are the nodes' models' own parameters: those of the
        units inside a composite model (a ``StandbyModel``, a
        ``LoadSharingModel``, a ``DegradingNode``) or of a nested diagram
        are not reached (see the guide's Greeks).

        Returns
        -------
        list of Lever
            The levers, in ``parameter_sensitivity``'s order.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> for lever in rbd.levers():
        ...     print(lever.key, lever.name, lever.value, lever.bounds)
        c alpha 100.0 (0.0, inf)
        c beta 2.0 (0.0, inf)
        """
        return _sensitivity.public_levers(self)

    def with_levers(self, values) -> "NonRepairableRBD":
        """A copy of this RBD with parameters at new values, each
        moved as ``parameter_sensitivity`` moves it: a node's model rebuilt
        with the parameter changed, a common-cause group's members' one
        model for every member, a group's own (``"ccf_beta"``, ...) in its
        model. ``levers()`` lists the parameters.

        Parameters
        ----------
        values : dict
            Each parameter's new value, by its
            [`Lever`][repyability.Lever] (from ``levers()``) or by its
            ``(key, name)``, as ``parameter_sensitivity`` reports it.

        Returns
        -------
        NonRepairableRBD
            The new RBD, built as this one was with the parameters moved;
            this one is unchanged.

        Raises
        ------
        ValueError
            For a parameter the RBD does not have (with the closest name),
            or a value its model refuses (one outside the lever's
            ``bounds``).
        TypeError
            If ``values`` is not a dict, a lever is neither a ``Lever`` nor
            a ``(key, name)``, or a value is not a number.

        Examples
        --------
        Twice the Weibull scale: at 100 the unit survives with probability
        ``exp(-(100 / 200) ** 2)``, about 0.7788, where it did with
        ``exp(-1)``:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "c"), ("c", "t")],
        ...     {"c": surv.Weibull.from_params([100, 2])},
        ... )
        >>> longer = rbd.with_levers({("c", "alpha"): 200.0})
        >>> round(float(longer.sf(100)), 4)
        0.7788
        """
        return _sensitivity.with_levers(self, values)

    def tornado(
        self,
        x: Optional[float] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        quantity: str = "reliability",
        ranges: Optional[dict] = None,
        relative: float = _sensitivity.TORNADO_RELATIVE,
    ) -> TornadoResult:
        """The numbers of a tornado chart: the system's reliability at
        ``x`` with each parameter at its low and at its high, every other
        at its value, the parameters sorted by how far they swing it.

        Where ``parameter_sensitivity`` gives each parameter's slope, this
        gives what a range of it does: each end is the RBD rebuilt with
        the parameter there (as ``with_levers`` builds it), its
        reliability worked out exactly (``sf``). A parameter's range is
        ``ranges[lever]`` where given, and otherwise a share ``relative``
        of its scale either way: of its value, or for a parameter on a
        log scale (a LogNormal's ``mu``) of 1, which moves the time it is
        the log of by that share. A range is cut to the parameter's range
        of values (``Lever.bounds``: a probability's to ``[0, 1]``), and
        its row says so. A regression node's covariate has no relative
        change (its zero is its unit's), nor has a parameter at 0, so
        without a range they are listed in ``skipped``, as is one whose
        RBD cannot be built or worked out at an end, with the reason.

        Parameters
        ----------
        x : float, optional
            One time. May be left out only for a fixed-probability RBD.
        working_nodes : Collection[Hashable], optional
            Nodes held working, as for ``sf``.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, as for ``sf``.
        quantity : str, optional
            ``"reliability"``, the one quantity.
        ranges : dict, optional
            ``{lever: (low, high)}``, each lever by its
            [`Lever`][repyability.Lever] (from ``levers()``) or its
            ``(key, name)``.
        relative : float, optional
            The share of each parameter's scale it moves either way where
            no range is given, in ``(0, 1)``; by default 0.1.

        Returns
        -------
        TornadoResult
            The base reliability, a [`TornadoRow`][repyability.TornadoRow]
            for each parameter, the largest swing first, and those
            skipped.

        Raises
        ------
        ValueError
            If ``x`` is left out for a time-varying RBD or is not one
            time, or a range or share is not valid.
        NotImplementedError
            Where ``sf`` refuses the RBD.

        Examples
        --------
        Two exponential units in series, failing at 0.01 and 0.02 an
        hour: at 10 hours the system survives with probability
        ``exp(-0.3)``, and a tenth more or less on the second's rate
        swings it the more:

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {"a": E([0.01]), "b": E([0.02])},
        ... )
        >>> result = rbd.tornado(10)
        >>> round(result.base_value, 4)
        0.7408
        >>> for row in result.rows:
        ...     print(row.key, round(row.value_low, 4),
        ...           round(row.value_high, 4))
        b 0.7558 0.7261
        a 0.7483 0.7334
        """
        one_of("quantity", quantity, ("reliability",))
        if x is None:
            if not self.is_fixed:
                raise ValueError(
                    "x is required: this RBD is time-varying (at least one "
                    "node model's probability depends on time)."
                )
            x = 1.0
        if np.ndim(x) != 0 or not is_number(x):
            raise ValueError(
                "tornado takes one time x (its rows are sorted by the swing "
                f"there), got {x!r}: call it once for each time."
            )
        self._held_nodes(working_nodes, broken_nodes)

        def evaluate(rbd) -> float:
            return float(
                np.ravel(rbd.sf(float(x), working_nodes, broken_nodes))[0]
            )

        return _sensitivity._tornado(
            self, evaluate, quantity, ranges, relative
        )

    def differential_importance(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
        *,
        over: str = "components",
        change: str = "uniform",
        kind: str = "failure",
        improving: bool = False,
        groups: Optional[Mapping[Hashable, Collection[Hashable]]] = None,
        rel_step: float = 1e-5,
    ) -> Dict[Any, Union[float, np.ndarray]]:
        """Each node's (or parameter's) share of the change in the system
        reliability when they all change together: the differential
        importance measure (DIM, Borgonovo & Apostolakis, 2001).

        In the guide's Greeks it is *DIM*, the shares of a change (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        ``DIM_i = dR/dtheta_i dtheta_i / sum_j dR/dtheta_j dtheta_j``, so
        the shares add up to 1, and a group's share is the sum of its
        members' (``groups``): what share of a possible gain lies in the
        valves, say, or in all the shape parameters. ``change="uniform"``
        moves every ``theta`` by as much; ``"proportional"`` each by the
        same fraction of itself.

        Over the nodes (``over="components"``), ``theta`` is each node's
        probability of failing (``kind="failure"``) or of working
        (``kind="success"``). A uniform change shares out the Birnbaum
        importance, either way; a proportional one the criticality
        importance of that ``kind`` (the failure-oriented one is the
        improvement potential over the system's unreliability). A node
        held working or failed takes no part (its share is 0).

        Over the parameters (``over="parameters"``), the derivatives are
        ``parameter_sensitivity``'s, keyed ``(node, parameter)`` (a
        common-cause group's under the tuple of its members), and a
        proportional change moves each parameter by the same fraction of
        its value.

        Effects that oppose (parameters that lower the reliability and
        others that raise it) give shares of either sign, and some beyond
        1; where they cancel, there is nothing to share out, and the
        shares are NaN. ``improving=True`` moves each parameter instead
        the way that raises the reliability (a scale up, a probability of
        failing down), so that every share is of a gain, between 0 and 1.
        A uniform change adds the same amount to parameters of different
        units (a scale in hours, a shape with none): over parameters, the
        proportional change is usually the one to ask for.

        Parameters
        ----------
        x : array_like, optional
            Time/s, as for ``birnbaum_importance`` (needed unless every
            node's probability is fixed).
        working_nodes : Collection[Hashable], optional
            Nodes held working, as for ``birnbaum_importance``.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, likewise.
        over : str, optional
            ``"components"`` (the default) or ``"parameters"``.
        change : str, optional
            ``"uniform"`` (the default) or ``"proportional"``.
        kind : str, optional
            Over the nodes, with a proportional change, which of each
            node's probabilities moves in proportion: ``"failure"`` (the
            default), of failing, or ``"success"``, of working.
        improving : bool, optional
            Move each parameter the way that raises the reliability, so
            that the shares are of a gain (each one's size, shared out),
            instead of every one up together (the default, the measure as
            defined). The nodes' shares are the same either way.
        groups : dict, optional
            ``{name: keys}``: each group's share, the sum of its keys'
            (nodes, or ``(node, parameter)`` pairs), instead of each key's.
        rel_step : float, optional
            The parameters' finite-difference step, as for
            ``parameter_sensitivity``.

        Returns
        -------
        dict
            The shares, by node, ``(node, parameter)`` or group name:
            floats for a single time, else arrays (NaN where the total is
            0).

        Raises
        ------
        ValueError
            For an unknown ``over``, ``change`` or ``kind``, a group naming
            an unknown key, or as ``birnbaum_importance`` and
            ``parameter_sensitivity`` do.

        Examples
        --------
        Two nodes in series, failing with probabilities 0.1 and 0.2: a
        uniform change moves the reliability by ``0.8 dq_a + 0.9 dq_b``
        (the Birnbaum importances), so ``a`` holds ``0.8 / 1.7`` of it:

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> F = FixedEventProbability.from_params
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {"a": F(0.1), "b": F(0.2)},
        ... )
        >>> shares = rbd.differential_importance()
        >>> {node: round(share, 4) for node, share in shares.items()}
        {'a': 0.4706, 'b': 0.5294}

        A proportional change weighs each by its probability of failing,
        ``0.1 * 0.8`` against ``0.2 * 0.9``:

        >>> shares = rbd.differential_importance(change="proportional")
        >>> round(shares["b"], 4)
        0.6923
        """
        from ._differential import (
            check,
            flattened,
            proportional_scales,
            shares,
        )

        check(over, change, kind)
        held = set(working_nodes or ()) | set(broken_nodes or ())
        if over == "components":
            if change == "uniform":
                values = self.birnbaum_importance(
                    x, working_nodes, broken_nodes
                )
            else:
                values = self.criticality_importance(
                    x, working_nodes, broken_nodes, kind
                )
            contributions = {
                node: (0.0 * np.asarray(v) if node in held else v)
                for node, v in values.items()
            }
        else:
            derivatives = flattened(
                self.parameter_sensitivity(
                    x, working_nodes, broken_nodes, rel_step=rel_step
                )
            )
            if change == "uniform":
                contributions = derivatives
            else:
                scale = proportional_scales(
                    _sensitivity._nonrepairable_levers(self), derivatives
                )
                contributions = {
                    key: np.asarray(d, dtype=float) * scale[key]
                    for key, d in derivatives.items()
                }
        scalar = x is None or np.ndim(x) == 0
        return shares(contributions, groups, scalar, improving)

    def joint_importance(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> Dict[Tuple[Hashable, Hashable], Union[float, np.ndarray]]:
        """The joint (second-order) importance of each pair of nodes:
        whether improving the two together is worth more than improving
        each (Hong & Lie, 1993; Armstrong, 1995).

        In the guide's Greeks it is *gamma*: complements or substitutes (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        ``JRI(i, j) = d2R / dR_i dR_j = R(1_i, 1_j) - R(1_i, 0_j) -
        R(0_i, 1_j) + R(0_i, 0_j)``, with ``R(1_i, 0_j)`` the system
        reliability with node ``i`` working and node ``j`` failed: how much
        node ``j``'s Birnbaum importance rises when node ``i`` goes from
        failed to working. Positive, the two are complements, as in series:
        improving either makes improving the other worth more. Negative,
        they are substitutes, as in parallel: either does the other's job.
        0 where neither changes what the other is worth.

        The system reliability being multilinear in the nodes', it is
        exact: each node's Birnbaum importance with the other held working,
        less that with it held failed (twice as many evaluations as there
        are nodes, not as pairs).

        With common-cause groups, the system's reliability given each of
        the pair working and failed is conditioned on their states, as
        ``birnbaum_importance`` conditions on one: a member's state says
        something of its group's shocks, so the system given it is a sum
        over the shock outcomes, and two members of one group are
        conditioned on their joint state (see [Common-cause
        failures](../guide/common-cause.md)). A node outside the groups is
        held. ``beta = 0`` gives the values without the group.

        Parameters
        ----------
        x : array_like, optional
            Time/s, as for ``birnbaum_importance``.
        working_nodes : Collection[Hashable], optional
            Nodes held working: their pairs are 0.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, likewise.

        Returns
        -------
        dict
            ``{(i, j): JRI}`` for each pair once, its nodes' names in
            order as text, and found either way round (the measure is
            symmetric): floats for a single time, else arrays.

        Raises
        ------
        ValueError
            As ``birnbaum_importance`` does.
        NotImplementedError
            If a common-cause group's member is held working or broken.

        Examples
        --------
        Two pumps in parallel, then a valve: the pumps are substitutes, and
        each is a complement of the valve.

        >>> from surpyval import FixedEventProbability
        >>> from repyability import NonRepairableRBD
        >>> F = FixedEventProbability.from_params
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {"p1": F(0.2), "p2": F(0.2), "v": F(0.1)},
        ... )
        >>> {pair: round(v, 4) for pair, v in rbd.joint_importance().items()}
        {('p1', 'p2'): -0.9, ('p1', 'v'): 0.2, ('p2', 'v'): 0.2}

        A shared cause striking both pumps (a tenth of their failures)
        makes one's failure a sign of the other's: with ``p1`` failed,
        ``p2`` is likelier to have failed too, so the valve is worth less
        then, and more of a complement of each pump. The pumps' pair is
        as before: given their states, the valve alone remains.

        >>> from repyability import BetaFactor, CCFGroup
        >>> grouped = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {"p1": F(0.2), "p2": F(0.2), "v": F(0.1)},
        ...     ccf_groups=[CCFGroup(["p1", "p2"], BetaFactor(0.1))],
        ... )
        >>> joint = grouped.joint_importance()
        >>> round(joint[("p1", "p2")], 4), round(joint[("p1", "v")], 4)
        (-0.9, 0.2635)
        """
        if self.ccf_groups:
            return Pairs(self._ccf_pairs(x, working_nodes, broken_nodes))
        # Every node's Birnbaum importance is asked with each node held
        # working and failed: the models are evaluated once for all.
        own = self._importance_inputs(_times(self, x)[0], (), ())
        return self._joint_pairs(
            lambda working, broken: self._birnbaum_from(
                x, own, working, broken
            ),
            working_nodes,
            broken_nodes,
        )

    def _time_scale(self) -> float:
        """The diagram's shortest typical failure time over its nodes (see
        ``model_scale``), to size a step at time 0 by; NaN if none has
        one."""
        scales = [model_scale(m) for m in self.reliabilities.values()]
        scales = [x for x in scales if np.isfinite(x) and x > 0.0]
        return min(scales) if scales else float("nan")

    def _node_density(self, node, x: np.ndarray) -> np.ndarray:
        """A node's failure density at the times ``x``: its model's own
        (``df``) where it has one, else by central differences of its
        probability of failing, as ``df`` takes the system's (one-sided
        near 0)."""
        return density(self.reliabilities[node], x)

    def _rate_parts(
        self, x: np.ndarray, working_nodes, broken_nodes
    ) -> Dict[Any, np.ndarray]:
        """Each node's part in the system reliability's rate of change at
        the times ``x`` (see ``reliability_rate``), and each common-cause
        group's, under the tuple of its members (see ``rate_parts``)."""
        return rate_parts(
            self.birnbaum_importance(x, working_nodes, broken_nodes),
            self._node_density,
            x,
            self.ccf_groups,
            inputs=lambda t: self._importance_inputs(
                t, working_nodes, broken_nodes
            ),
            fails=lambda p, q: self._ccf_system_pair(
                p, q, working_nodes or (), broken_nodes or ()
            )[1],
            scale=self._time_scale,
            held=set(working_nodes or ()) | set(broken_nodes or ()),
        )

    def reliability_rate(
        self,
        x: ArrayLike,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> RateBreakdown:
        """How fast the system reliability is falling at each time ``x``,
        and which nodes are bringing it down.

        In the guide's Greeks it is *theta*: what is moving the system now (see
        [Sensitivities: the Greeks](../guide/greeks.md)).

        The nodes failing independently, the system reliability is
        multilinear in theirs, so

        ``dR/dt = sum_i I_B^i(t) dR_i/dt = -sum_i I_B^i(t) f_i(t)``

        exactly: the system's failure density, ``f(t) = -dR/dt``, split
        among the nodes, each term the density with which that node's
        failure is the one that fails the system then. Integrated over
        time, it is ``barlow_proschan_importance``. A node's density is its
        model's own (``df``) where it has one, else by differences of its
        reliability, as ``df`` takes the system's; with common-cause groups
        a group's part (its members together, under the tuple of their
        names) is the system's change with its members' lives moved on and
        the rest held, by differences too.

        Parameters
        ----------
        x : array_like
            Time/s, a number or an array.
        working_nodes : Collection[Hashable], optional
            Nodes held working: their part is 0.
        broken_nodes : Collection[Hashable], optional
            Nodes held failed, likewise.

        Returns
        -------
        RateBreakdown
            The system reliability's ``rate`` of change (``-df``: a float
            for a number ``x``, else an array) and each node's (and
            group's) part in it, ``node_rate``; no jumps.

        Raises
        ------
        ValueError
            As ``birnbaum_importance`` does.

        Examples
        --------
        Two pumps in parallel, then a valve: at 50 the valve is bringing
        the system down about as fast as the two pumps together.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> rbd = NonRepairableRBD(
        ...     [("s", "p1"), ("s", "p2"), ("p1", "v"), ("p2", "v"),
        ...      ("v", "t")],
        ...     {
        ...         "p1": surv.Weibull.from_params([100, 2]),
        ...         "p2": surv.Weibull.from_params([100, 2]),
        ...         "v": surv.Weibull.from_params([200, 1.5]),
        ...     },
        ... )
        >>> rate = rbd.reliability_rate(50)
        >>> {node: round(part, 5) for node, part in rate.node_rate.items()}
        {'p1': -0.00152, 'p2': -0.00152, 'v': -0.00315}
        >>> round(rate.rate, 5) == round(-rbd.df(50), 5)
        True
        """
        times = np.atleast_1d(np.asarray(x, dtype=float))
        flat = times.ravel()
        parts = self._rate_parts(flat, working_nodes, broken_nodes)
        rate = np.zeros(flat.shape)
        for part in parts.values():
            rate = rate + part

        def shaped(values: np.ndarray):
            if np.ndim(x) == 0:
                return float(values[0])
            return values.reshape(times.shape)

        return RateBreakdown(
            x=shaped(flat),
            rate=shaped(rate),
            node_rate={key: shaped(part) for key, part in parts.items()},
            jump_times=np.empty(0),
            jumps=np.empty(0),
            node_jumps={key: np.empty(0) for key in parts},
        )

    def barlow_proschan_importance(
        self,
        x: Optional[ArrayLike] = None,
        working_nodes: Optional[Collection[Hashable]] = None,
        broken_nodes: Optional[Collection[Hashable]] = None,
    ) -> Dict[Any, Union[float, np.ndarray]]:
        """Each node's Barlow-Proschan importance: the probability that the
        system's failure is caused by the node's (Barlow & Proschan,
        1975), given that the system fails by ``x``, or over its whole life.

        In the guide's Greeks it is *theta*, integrated: who caused the
        failures (see [Sensitivities: the Greeks](../guide/greeks.md)).

        A node's failure fails the system when the node is critical then,
        so the probability that the system has failed by ``x``, through
        node ``i``, is ``integral_0^x I_B^i(t) dF_i(t)``: its Birnbaum
        importance integrated against its own failures, ``F_i`` its
        probability of having failed (which is its part of the system's
        failure density, ``reliability_rate``, integrated over time). Its
        share of the sum over the nodes, the probability that the system
        fails after 0 and by ``x``, is the node's importance; the shares
        add up to 1. With ``x`` left out the integrals run over the whole
        life. A common-cause group's part is its members' together, under
        the tuple of their names.

        What has failed at 0 already (units dead on arrival, a node of a
        fixed probability) is in no node's part. Nodes that fail at one and
        the same time, as two lives of exactly 30 do, share what their
        failures do then as if each came on gradually, in step.

        The integrals are numerical and need no density: a life may start
        with an infinite failure rate (a Weibull life of a shape below 1)
        or end at a fixed time.

        Parameters
        ----------
        x : array_like, optional
            Time/s by which the system has failed, a number or an array; by
            default its whole life.
        working_nodes : Collection[Hashable], optional
            Nodes held working (they cause nothing).
        broken_nodes : Collection[Hashable], optional
            Nodes held failed (likewise).

        Returns
        -------
        dict
            Each node's share (and each common-cause group's): floats for a
            number ``x`` or the whole life, else arrays. NaN where the
            system cannot have failed.

        Raises
        ------
        ValueError
            For a negative time, if every node is a fixed probability (the
            system then has no lifetimes), or as ``birnbaum_importance``
            does.

        Examples
        --------
        Two nodes in series, with failure rates 1 and 3: the second causes
        three quarters of the system's failures.

        >>> import surpyval as surv
        >>> from repyability import NonRepairableRBD
        >>> E = surv.Exponential.from_params
        >>> rbd = NonRepairableRBD(
        ...     [("s", "a"), ("a", "b"), ("b", "t")],
        ...     {"a": E([1.0]), "b": E([3.0])},
        ... )
        >>> shares = rbd.barlow_proschan_importance()
        >>> {node: round(share, 6) for node, share in shares.items()}
        {'a': 0.25, 'b': 0.75}
        """
        self._require_failures()
        return _barlow_proschan.shares(
            self._system_values(working_nodes, broken_nodes),
            self.reliabilities.values(),
            x,
        )

    def _system_values(self, working_nodes, broken_nodes) -> SystemValues:
        """What the measures over time need of the diagram, with nodes held
        working and failed (after checking them) and without its perfect
        junctions."""
        working, broken = self._held_nodes(working_nodes, broken_nodes)
        junctions = self._junctions()

        def system(p, q) -> Tuple[np.ndarray, np.ndarray]:
            if self.ccf_groups:
                return self._ccf_system_pair(p, q, working, broken)
            works, fails = self._system_probabilities(p, q)
            assert works is not None  # asked for
            return works, fails

        def importances(p, q) -> Tuple[dict, np.ndarray, np.ndarray]:
            if self.ccf_groups:
                found = self._ccf_measure_at("birnbaum", p, q, working, broken)
                works, fails = system(p, q)
            else:
                found, works, fails, _, _ = self._importances(p, q)
            return (
                {n: v for n, v in found.items() if n not in junctions},
                works,
                fails,
            )

        return SystemValues(
            lambda t: self._importance_inputs(t, working, broken),
            system,
            importances,
            tuple(tuple(group.members) for group in self.ccf_groups),
        )
