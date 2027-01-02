"""Parameter uncertainty in a repairable diagram (#200): the spread of its
availability (in the long run, at times or over a mission) and of its cost
rate over plausible models of its components, and each uncertain input's
share of that spread (its uncertainty importance, vega).

A component of a ``RepairableRBD`` has several models (its roles): its life
(``"reliability"``), its repair (``"repairability"``), the delay before it
(``"repair_delay"``), and the durations of its preventive maintenance and of
its tests (``"preventive.duration"``, ``"inspection.duration"``), named as
``parameter_sensitivity``'s levers are.
Each may be uncertain, and is drawn as ``NonRepairableRBD.sf_uncertainty``
draws a node's model (see ``uncertainty``): from a fit's parameter
covariance or a Bayesian fit's posterior, distributions over its
parameters, or a list of models. A
common-cause group's model may be uncertain too. An input is a node, a
population of nodes sharing a model (a tuple), or a common-cause group;
a node may come under several inputs, a role under one (#214): a fleet's
life fit, shared by pumps whose repairs were recorded apart, is one input
of the pumps' lives, and each pump's repair one of its own.

Each draw is the diagram rebuilt from its constructor's arguments with the
drawn models, and its value worked out as for the diagram itself (exactly,
or numerically): one evaluation a draw, cheap in the long run, the
components' curves' cost over time. A phased mission's and a campaign's
lives and repairs are drawn by the same functions, which read them as a
diagram's components (``_mission_uncertainty.Models``).

The uncertainty importance takes the delta method (``parameter_
sensitivity``'s derivatives, against each input's parameter covariance) or
the Sobol indices from draws (Jansen's estimators), as
``NonRepairableRBD.uncertainty_importance`` does.
"""

import difflib
from collections.abc import Mapping
from functools import partial
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

import numpy as np

from repyability.rbd._bayesian_life import PosteriorPredictive
from repyability.rbd._overrides import refuse_in_draws
from repyability.rbd.results import (
    NPVUncertainty,
    UncertaintyImportance,
    UncertaintyResult,
)
from repyability.rbd.routes import Refused, refusal
from repyability.utils.checks import (
    one_of,
)

from .uncertainty import (
    DELTA_HOLDS,
    DELTA_INSTEAD,
    FIT,
    GIVEN,
    NPV_SHARES_HOLD,
    NPV_SHARES_INSTEAD,
    band,
    carried,
    check_draws,
    draw_ccf_models,
    draw_models,
    draw_with,
    fitted_object,
    gathered,
    half_named,
    input_label,
    is_fit,
    left_out,
    rebuilt_by_surpyval,
    require_levers,
    shares_fit,
    split_group_levers,
    varied_ccf_parameters,
    varied_parameters,
)

#: A component's models that can be uncertain, by the names of
#: ``parameter_sensitivity``'s levers.
ROLES = (
    "reliability",
    "repairability",
    "repair_delay",
    "preventive.duration",
    "inspection.duration",
)
#: The quantities, by the name of their method less ``_uncertainty``.
QUANTITIES = (
    "mean_availability",
    "point_availability",
    "mission_availability",
    "expected_cost_rate",
)
#: What to do about a state whose unit has a model of its own (see
#: ``_overrides.refuse_in_draws``).
OWN_MODEL = (
    "Leave it out of the state, which then gives its age alone: the draws are "
    "of the node's own life. For the range that the unit's model gives, work "
    "the value itself out from this state (without the draws), once for each "
    "of a number of models drawn from its fit."
)
#: The quantities' other names: ``parameter_sensitivity``'s (#232).
QUANTITY_NAMES = {"cost_rate": "expected_cost_rate"}


def model_of(spec: dict, role: str):
    """A component's model in ``role`` (see ``ROLES``), from its spec dict;
    None where it has none (a repair in no time, say)."""
    if "." not in role:
        model = spec.get(role)
    else:
        options = spec.get(role.split(".")[0])
        model = options.get("duration") if isinstance(options, dict) else None
    return model if hasattr(model, "sf") else None


def with_model(spec: dict, role: str, model) -> dict:
    """A component's spec dict with its model in ``role`` replaced."""
    if "." not in role:
        return {**spec, role: model}
    key = role.split(".")[0]
    return {**spec, key: {**spec[key], "duration": model}}


class Source(NamedTuple):
    """An uncertain input of nodes: the key it was given under, its nodes,
    and the uncertainty of each of their uncertain models, by role."""

    key: Hashable
    members: tuple
    specs: Dict[str, Any]


def _spec(rbd, node) -> Optional[dict]:
    """A component's spec dict (see ``_sensitivity._as_spec``), or None
    for a node without models of its own (a nested RBD, a junction)."""
    from ._sensitivity import _as_spec

    return _as_spec(rbd._init_args["components"][node])


def _given_process(rbd, node):
    """The fitted repairable-unit process (Crow-AMSAA, Duane, HPP or a
    generalised renewal process) a component was given as its life, which
    it holds as the life and repair it is (``_processes.as_spec``); None
    for any other life."""
    from ._processes import _translated

    given = getattr(rbd, "_given_lives", {}).get(node)
    if given is None:
        return None
    try:
        return given if _translated(given) is not None else None
    except ValueError:
        return None


def _models(rbd, node, fit: bool = False) -> Dict[str, Any]:
    """A component's models by role. With ``fit``, the models ``"fit"``
    draws: a fitted process given as its life (held as the life and repair
    it is) is its life model there, drawn from the process's own fit."""
    spec = _spec(rbd, node)
    if spec is None:
        return {}
    models = {r: model_of(spec, r) for r in ROLES}
    process = _given_process(rbd, node) if fit else None
    if process is not None:
        models["reliability"] = process
    return models


def _drawn_model(rbd, node, role: str, spec):
    """The model of a component's ``role`` its uncertainty ``spec`` draws:
    for ``"fit"``, a fitted process given as its life (see ``_models``)."""
    fit = isinstance(spec, str) and spec == FIT
    return _models(rbd, node, fit)[role]


def _roles(spec: Any, models: dict, label: str) -> Dict[str, Any]:
    """The uncertainty of each of a component's uncertain models: ``spec``
    is ``"fit"`` (every one of its models that is a fit with a parameter
    covariance), ``{role: uncertainty}`` (a mapping whose keys are all
    roles), or one uncertainty, of its life."""
    if isinstance(spec, str) and spec == FIT:
        out = {
            role: FIT
            for role, model in models.items()
            if model is not None and is_fit(model)
        }
        if not out:
            held = [r for r, model in models.items() if model is not None]
            raise ValueError(
                f"{label}: none of its models ({', '.join(held)}) is a "
                "surpyval fit with a parameter covariance or a Bayesian "
                "fit, which 'fit' draws from. Give distributions over a "
                "model's parameters, or a list of models, by role: "
                "{'reliability': ...}, for example."
            )
        return out
    if isinstance(spec, Mapping) and spec and all(k in ROLES for k in spec):
        for role in spec:
            if models.get(role) is None:
                raise ValueError(
                    f"{label} has no {role} model to draw (it is not a "
                    "model, or it has none)."
                )
        return dict(spec)
    if isinstance(spec, Mapping) and spec:
        _require_parameters_or_roles(spec, models.get("reliability"), label)
    if models.get("reliability") is None:
        raise ValueError(f"{label} has no life model to draw.")
    return {"reliability": spec}


def _require_parameters_or_roles(spec: Mapping, life, label: str) -> None:
    """Raise if ``spec``, distributions by the life's parameter names or
    uncertainties by role, has a key that is neither one of the life's
    parameters nor a role: saying which it is likelier meant, and what each
    may be (#232)."""
    dist = getattr(life, "dist", None)
    names = [str(name) for name in getattr(dist, "parameter_names", ())]
    roles = [key for key in spec if key in ROLES]
    unknown = [key for key in spec if key not in ROLES and key not in names]
    if roles and len(roles) < len(spec):
        raise ValueError(
            f"{label}: {sorted(map(str, set(spec) - set(roles)))} and "
            f"{roles} mix roles and parameters: give uncertainties by role "
            f"({', '.join(ROLES)}), or distributions over the life's "
            f"parameters ({', '.join(names) or 'none'}), not both."
        )
    if unknown:
        close = [
            match
            for key in unknown
            for match in difflib.get_close_matches(
                str(key), list(ROLES) + names, n=1
            )
        ]
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise ValueError(
            f"{label}: {sorted(map(str, unknown))} are neither roles "
            f"({', '.join(ROLES)}) nor parameters of its life's model "
            f"({', '.join(names) or 'none'}).{hint}"
        )


def _alike(rbd) -> List[Any]:
    """The common-cause groups whose members carry one model, so that
    their uncertainty is drawn together: each but those of shocks at
    rates of their own (``Shocks``), whose members keep a model each."""
    from .ccf import Shocks

    return [g for g in rbd.ccf_groups if not isinstance(g.model, Shocks)]


def fitted(
    rbd, out: Optional[Dict[str, Set[Hashable]]] = None
) -> Dict[Hashable, Dict[str, str]]:
    """The uncertainty drawn when none is given: ``"fit"`` for every one
    of the components' models that is a surpyval fit with a parameter
    covariance, drawn once for all the nodes holding that fitted object in
    that role, and for a common-cause group's members carrying one model
    (``_alike``) together:
    ``{node or tuple of nodes: {role: "fit"}}``, by first node and role, a
    node under as many keys as it has populations. Without the nodes
    ``out``, by role."""
    out = out or {}
    order = {node: i for i, node in enumerate(rbd.components)}
    drawn: Dict[tuple, Dict[str, str]] = {}
    for role in ROLES:
        parent: Dict[Hashable, Hashable] = {}

        def root(node):
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        first: Dict[int, Hashable] = {}
        for node in rbd.components:
            if node in out.get(role, ()):
                continue
            model = _models(rbd, node, fit=True).get(role)
            if model is not None and is_fit(model):
                parent[node] = node
                key = id(fitted_object(model))
                parent[root(node)] = root(first.setdefault(key, node))
        for group in _alike(rbd):
            inside = [m for m in group.members if m in parent]
            for member in inside[1:]:
                parent[root(member)] = root(inside[0])
        together: Dict[Hashable, list] = {}
        for node in parent:
            together.setdefault(root(node), []).append(node)
        for nodes in together.values():
            drawn.setdefault(tuple(nodes), {})[role] = FIT
    # By their first node, then role: a node's own inputs where it comes.
    return {
        nodes[0] if len(nodes) == 1 else nodes: roles
        for nodes, roles in sorted(
            drawn.items(),
            key=lambda item: (
                order[item[0][0]],
                ROLES.index(next(iter(item[1]))),
            ),
        )
    }


def by_default(rbd) -> Dict[Hashable, Dict[str, str]]:
    """``fitted``'s, as an analysis given no uncertainty takes it: with a
    warning of each fit it leaves out (``uncertainty.left_out``)."""
    models = {node: _models(rbd, node, fit=True) for node in rbd.components}

    def label(role: str, nodes: tuple) -> str:
        named = input_label("node", nodes)
        return f"The {role} of {named[0].lower()}{named[1:]}"

    return fitted(
        rbd,
        {
            role: left_out(
                {
                    node: held[role]
                    for node, held in models.items()
                    if held.get(role) is not None
                },
                partial(label, role),
            )
            for role in ROLES
        },
    )


def nested_fits(rbd) -> list:
    """The nested RBDs (by node) holding a fitted model the default
    uncertainty would draw if they were this diagram's own components:
    they are not drawn here (a nested diagram's own uncertainty methods
    take them)."""
    from .repairable_rbd import RepairableRBD

    return [
        node
        for node, component in rbd.components.items()
        if isinstance(component, RepairableRBD)
        and (fitted(component) or nested_fits(component))
    ]


def require_fitted(rbd, drawn: Optional[Mapping] = None) -> None:
    """Raise (``Refused``) unless some component's model is a surpyval
    fit with a parameter covariance, which the uncertainty is drawn from
    by default (``drawn``, or else ``fitted``): the message names the
    nested RBDs whose fits are not drawn here, if any."""
    if fitted(rbd) if drawn is None else drawn:
        return
    inside = nested_fits(rbd)
    nested = (
        ""
        if not inside
        else (
            f" (the fits inside nested RBD {inside[0]!r} are not drawn "
            "here: its own uncertainty methods take them)"
        )
    )
    raise Refused(
        "No component's model is a surpyval fit with a parameter "
        "covariance, or a Bayesian fit, which the uncertainty is drawn "
        f"from by default{nested}: "
        "give the uncertain nodes, uncertainty={node: 'fit'} or {node: "
        "{parameter: distribution}}, for example."
    )


def route_notes(rbd) -> Tuple[str, str]:
    """What ``analysis_routes`` says of the models ``rbd`` holds: added to
    the route of a range over their uncertainty, and to that of the delta
    method's shares."""

    def named(models) -> str:
        return ", ".join(map(repr, models))

    def holding(kind, fit: bool) -> list:
        return [
            node
            for node in rbd.components
            if any(
                model is not None and kind(model)
                for model in _models(rbd, node, fit).values()
            )
        ]

    # By default every fitted model is drawn: without one, the uncertain
    # nodes must be given (a nested RBD's fits are not drawn here).
    unfitted = refusal(lambda: require_fitted(rbd))
    bayesian = holding(lambda m: isinstance(m, PosteriorPredictive), False)
    rebuilt = holding(rebuilt_by_surpyval, True)
    ranged, varied = "", ""
    if bayesian:
        ranged += (
            f" The Bayesian fits (of {named(bayesian)}) are drawn from their "
            "posteriors, a credible band, the nominal value their posterior "
            "predictives'."
        )
        varied += (
            " The delta method refuses a Bayesian fit, which has a "
            "posterior, not one value of its parameters to move: "
            "method='sobol' takes it."
        )
    if unfitted:
        ranged += f" Given no uncertainty, it refuses: {unfitted}"
    if rebuilt:
        varied += (
            " The delta method refuses the fits drawn through surpyval's "
            f"with_params (of {named(rebuilt)}), whose parameters are not "
            "levers of parameter_sensitivity: method='sobol' takes them."
        )
    return ranged, varied


def sources(
    rbd, uncertainty
) -> Tuple[List[Source], Dict[int, Tuple[Any, Any]]]:
    """The uncertain inputs, checked: the nodes' (see ``Source``), and for
    each common-cause group whose model is uncertain, by its index, its key
    and its uncertainty. By default, every fitted model (``fitted``). A
    node may come under several inputs, a role of it under one; given, an
    input drawn without other nodes holding the same model object, which
    are left as they are, is warned about."""
    from .non_repairable_rbd import NonRepairableRBD

    given = uncertainty is not None
    if uncertainty is None:
        uncertainty = by_default(rbd)
        require_fitted(rbd, uncertainty)
    if not uncertainty:
        raise ValueError(
            "Give the uncertain nodes: uncertainty={node: 'fit'}, for "
            "example."
        )
    out: List[Source] = []
    groups: Dict[int, Tuple[Any, Any]] = {}
    # Each node's roles given so far.
    seen: set = set()
    for key, spec in uncertainty.items():
        index = next(
            (i for i, g in enumerate(rbd.ccf_groups) if key is g), None
        )
        if index is not None:
            if index in groups:
                raise ValueError(
                    f"Common-cause group {list(key.members)!r} is given an "
                    "uncertainty twice: under the CCFGroup and under its "
                    "members."
                )
            groups[index] = (key, spec)
            continue
        # A group's own parameters under its members' tuple, named as its
        # levers are (ccf_beta, ...), go to its model.
        index, own, spec = split_group_levers(key, spec, rbd.ccf_groups)
        if index is not None and own:
            if index in groups:
                raise ValueError(
                    f"Common-cause group {list(key)!r} is given an "
                    "uncertainty twice: under the CCFGroup and as "
                    f"{list(own)!r} under its members."
                )
            groups[index] = (rbd.ccf_groups[index], own)
            if not spec:
                continue
        members = (
            key
            if isinstance(key, tuple) and key not in rbd.components
            else (key,)
        )
        for node in members:
            if node not in rbd.components:
                raise ValueError(
                    f"{node!r} in uncertainty is not a component node."
                )
            if _spec(rbd, node) is None:
                raise ValueError(
                    f"Node {node!r} has no models of its own to draw (a "
                    "nested RBD or a junction): the models inside a nested "
                    "RBD are not drawn here. Give its own uncertainty "
                    "methods its components' uncertainty."
                )
        label = input_label("node", members)
        models = _models(rbd, members[0])
        fit = isinstance(spec, str) and spec == FIT
        roles = _roles(
            spec, _models(rbd, members[0], fit) if fit else models, label
        )
        for node in members:
            for role in roles:
                if (node, role) in seen:
                    raise ValueError(
                        f"The {role} of node {node!r} is given an "
                        "uncertainty twice."
                    )
                seen.add((node, role))
        for node in members[1:]:
            theirs = _models(rbd, node)
            for role in roles:
                if not (
                    NonRepairableRBD._same_model(
                        theirs.get(role), models[role]
                    )
                    or shares_fit(theirs.get(role), models[role])
                ):
                    raise ValueError(
                        f"Nodes {list(members)!r} share their uncertainty, "
                        f"so they must have the same {role} model."
                    )
        out.append(Source(key, tuple(members), roles))
    for group in _alike(rbd):
        for role in ROLES:
            holders = [
                s.members
                for s in out
                if role in s.specs and set(s.members) & set(group.members)
            ]
            if holders and (
                len(holders) > 1 or not set(group.members) <= set(holders[0])
            ):
                raise ValueError(
                    f"Nodes {list(group.members)!r} are a common-cause "
                    "group, whose members carry one model: give their "
                    "uncertainty together, in one tuple of nodes (e.g. "
                    f"{{{tuple(group.members)!r}: 'fit'}})."
                )
    if given:
        for item in out:
            models = _models(rbd, item.members[0], fit=True)
            for role in item.specs:
                others = [
                    node
                    for node in rbd.components
                    if node not in item.members
                    and (node, role) not in seen
                    and models[role] is not None
                    and shares_fit(
                        _models(rbd, node, fit=True).get(role), models[role]
                    )
                ]
                if others:
                    who = (
                        f"node {item.members[0]!r}"
                        if len(item.members) == 1
                        else f"nodes {list(item.members)!r}"
                    )
                    half_named(
                        f"The {role} of {who}",
                        others,
                        f"{role} model",
                        {tuple(item.members) + tuple(others): {role: FIT}},
                    )
    return out, groups


def _drawn(
    rbd,
    inputs: List[Source],
    groups: Dict[int, Tuple[Any, Any]],
    count: int,
    source,
) -> Tuple[List[Dict[str, list]], list]:
    """``draws``'s ``count`` models of each input's roles and of each
    common-cause group's, their randomness from ``source``."""
    drawn = []
    for item in inputs:
        node = item.members[0]
        label = input_label("node", item.members)
        drawn.append(
            {
                role: draw_models(
                    _drawn_model(rbd, node, role, spec),
                    spec,
                    count,
                    source,
                    f"The {role} of {label[0].lower()}{label[1:]}",
                )
                for role, spec in item.specs.items()
            }
        )
    # The common-cause models after the nodes', as in a NonRepairableRBD.
    drawn_groups = [
        (
            draw_ccf_models(group, groups[i][1], count, source)
            if i in groups
            else None
        )
        for i, group in enumerate(rbd.ccf_groups)
    ]
    return drawn, drawn_groups


def require_drawable(rbd, uncertainty) -> None:
    """Raise where ``uncertainty`` is not one the repairable ``rbd``'s
    uncertainty methods draw, as they would, with nothing drawn."""
    inputs, groups = sources(rbd, uncertainty)
    _drawn(rbd, inputs, groups, 0, np.random.default_rng(0))


def draws(
    rbd,
    inputs: List[Source],
    groups: Dict[int, Tuple[Any, Any]],
    n: int,
    seed,
    sampling: str = "random",
    paired: bool = False,
) -> Tuple[List[Dict[str, list]], list]:
    """``n`` plausible models of each input's uncertain roles (one dict of
    lists by role, for each input), and of each common-cause group's
    model (None for a certain one); ``paired``, two independent sets one
    after the other. With ``sampling="sobol"``, from a scrambled Sobol
    sequence's points, a pair's sets from dimensions of their own (as
    ``NonRepairableRBD._uncertain_draws``)."""
    check_draws(n)

    def draw(count: int, source) -> Tuple[List[Dict[str, list]], list]:
        return _drawn(rbd, inputs, groups, count, source)

    def join(first, second):
        return (
            [
                {role: a[role] + b[role] for role in a}
                for a, b in zip(first[0], second[0])
            ],
            [
                None if a is None else a + b
                for a, b in zip(first[1], second[1])
            ],
        )

    return draw_with(draw, n, seed, sampling, paired, join)


def band_of(rbd, inputs: List[Source], groups: Dict[int, Any]) -> str:
    """What the band over draws of ``inputs`` and the common-cause
    ``groups`` is (``uncertainty.band``): credible, confidence, given or
    mixed."""
    from .uncertainty import input_band

    kinds = [
        input_band(_models(rbd, item.members[0])[role], spec)
        for item in inputs
        for role, spec in item.specs.items()
    ]
    return band(kinds + [GIVEN] * len(groups))


def changes(rbd, inputs, drawn, drawn_groups, i: int) -> Dict[str, Any]:
    """What the ``i``-th draw changes: the spec of each node with a drawn
    model (``"components"``), and the common-cause groups, if one's model
    is drawn (``"ccf_groups"``)."""
    from ._processes import _translated
    from .ccf import CCFGroup

    # A node under several inputs takes each one's roles (#214).
    respecified: Dict[Hashable, Any] = {}
    for item, by_role in zip(inputs, drawn):
        first = _models(rbd, item.members[0])
        for node in item.members:
            # A node with no models of its own is refused by ``sources``.
            spec: Any = respecified.get(node)
            if spec is None:
                spec = _spec(rbd, node)
            own = _models(rbd, node)
            for role, models in by_role.items():
                (model,) = carried([models[i]], first[role], own[role])
                if role == "reliability" and model is not own[role]:
                    if _translated(model) is not None:
                        # A drawn process: the constructor makes it the
                        # life and repair it is again.
                        spec = {k: v for k, v in spec.items() if k != "repair"}
                spec = with_model(spec, role, model)
            respecified[node] = spec
    changed: Dict[str, Any] = {"components": respecified}
    if any(models is not None for models in drawn_groups):
        changed["ccf_groups"] = [
            group if models is None else CCFGroup(group.members, models[i])
            for group, models in zip(rbd.ccf_groups, drawn_groups)
        ]
    return changed


def build(rbd, inputs, drawn, drawn_groups, i: int):
    """The diagram with the ``i``-th draw's models, and the curves
    ``rbd`` keeps of the components no input draws (see
    ``RepairableRBD._keeping_curves``)."""
    from . import _curves

    args = rbd._init_args
    changed = changes(rbd, inputs, drawn, drawn_groups, i)
    changed["components"] = {**args["components"], **changed["components"]}
    built = type(rbd)(**{**args, **changed})
    # The curves of the components no input draws are the diagram's own.
    built._curve_keep = _curves._kept_for(rbd, built)
    return built


def value(rbd, of: str, x, state) -> np.ndarray:
    """The quantity ``of`` of a diagram, as a flat array (one value, or one
    for each of ``x``)."""
    if of == "mean_availability":
        out: Any = rbd.mean_availability()
    elif of == "expected_cost_rate":
        out = rbd.expected_cost_rate()
    elif of == "point_availability":
        out = rbd.point_availability(x, state=state)
    else:
        out = rbd.mission_availability(x, state=state)
    return np.atleast_1d(np.asarray(out, dtype=float)).ravel()


def samples(
    rbd, of: str, x, state, inputs, drawn, drawn_groups, n: int
) -> np.ndarray:
    """The quantity for each of ``n`` draws (a row each)."""
    return np.vstack(
        [
            value(build(rbd, inputs, drawn, drawn_groups, i), of, x, state)
            for i in range(n)
        ]
    )


def check(rbd, of: str, x, state) -> None:
    """Raise for a quantity, times or state the quantity does not take."""
    if of not in QUANTITIES:
        raise ValueError(f"of must be one of {list(QUANTITIES)}, got {of!r}.")
    if of in ("point_availability", "mission_availability"):
        if x is None:
            raise ValueError(
                "x is required: the times (or the missions' lengths) at "
                "which the availability is uncertain."
            )
        refuse_in_draws(state, OWN_MODEL)
        return
    if x is not None:
        raise ValueError(f"x is not taken for of={of!r}, a long-run value.")
    if state is not None:
        raise ValueError(
            f"state is where the components start from, which a long-run "
            f"value (of={of!r}) does not depend on."
        )


def _sensitivities(rbd, of: str, x, state, rel_step) -> dict:
    """``parameter_sensitivity``'s derivatives of the quantity ``of``."""
    kwargs: Dict[str, Any] = {"rel_step": rel_step}
    if of == "point_availability":
        kwargs.update(x=x, state=state)
    elif of == "mission_availability":
        if np.ndim(x) == 0:
            kwargs.update(window=x, state=state)
        else:
            # A sensitivity for each mission's length (#226), stacked.
            each = [
                rbd.parameter_sensitivity(
                    rel_step=rel_step, window=float(w), state=state
                )
                for w in np.asarray(x, dtype=float).ravel()
            ]
            return {
                key: {
                    lever: np.array(
                        [float(np.ravel(one[key][lever])[0]) for one in each]
                    )
                    for lever in levers
                }
                for key, levers in each[0].items()
            }
    if of == "expected_cost_rate":
        kwargs["of"] = "cost_rate"
    return rbd.parameter_sensitivity(**kwargs)


def delta(
    rbd,
    of: str,
    x,
    state,
    inputs,
    groups,
    rel_step=None,
    derivatives=None,
    held=None,
    instead=None,
    lever=None,
) -> list:
    """``_delta``, with the offset fits whose likelihood has no finite
    maximum said in one warning (``uncertainty.gathered``)."""
    from .uncertainty import gathered

    return gathered(
        lambda: _delta(
            rbd,
            of,
            x,
            state,
            inputs,
            groups,
            rel_step,
            derivatives,
            held,
            instead,
            lever or "{role}.{name}".format,
        )
    )


def _delta(
    rbd,
    of: str,
    x,
    state,
    inputs,
    groups,
    rel_step,
    derivatives,
    held,
    instead,
    lever,
) -> list:
    """Each input's part of the quantity's variance by the delta method:
    ``g^T Sigma g`` over its uncertain roles, ``g`` the quantity's
    derivatives in a role's parameters (``parameter_sensitivity``'s levers,
    summed over a population's nodes: they move together) and ``Sigma``
    their covariance (see ``uncertainty.varied_parameters``); or, given,
    ``derivatives`` of another quantity, as ``parameter_sensitivity``
    gives them (by key, a mapping of lever names to derivatives). ``held``:
    why an estimated offset is held, and what to do instead
    (``uncertainty.varied_parameters``'s), and ``instead``, what draws a
    model whose parameters are no levers (``uncertainty.require_levers``'s);
    the delta method's own by default. ``lever(role=, name=)``: what the
    lever of a role's parameter is called."""
    from ._model_utils import markov_spec, parametric_spec

    if derivatives is None:
        derivatives = _sensitivities(rbd, of, x, state, rel_step)
    size = int(np.size(x)) if x is not None else 1
    group_of = {m: tuple(g.members) for g in rbd.ccf_groups for m in g.members}

    def derivative(nodes, name) -> np.ndarray:
        """The quantity's in the parameter ``name`` of all of ``nodes``,
        which move together: their own levers', and those of the
        common-cause groups they make up, whose members' lever is one,
        under their tuple, where they hold it at one value."""
        own = [n for n in nodes if name in derivatives.get(n, {})]
        rest = {group_of.get(n, ()): n for n in nodes if n not in own}
        for group, node in rest.items():
            if not (
                set(group) <= set(nodes) and name in derivatives.get(group, {})
            ):
                raise ValueError(
                    f"No derivative of the {of} in {name!r} of {node!r}: "
                    "its model's parameters are not levers of "
                    "parameter_sensitivity, which the delta method moves: "
                    f"{instead or DELTA_INSTEAD}"
                )
        out = np.zeros(size)
        for key in [*rest, *own]:
            out += np.asarray(derivatives.get(key)[name], float).ravel()
        return out

    parts = []
    for item in inputs:
        models = _models(rbd, item.members[0])
        label = input_label("node", item.members)
        part = np.zeros(size)
        for role, spec in item.specs.items():
            what = f"The {role} of {label[0].lower()}{label[1:]}"
            drawn = _drawn_model(rbd, item.members[0], role, spec)
            require_levers(drawn, spec, what, instead or DELTA_INSTEAD)
            positions, _, covariance, _ = varied_parameters(
                drawn, spec, what, held or DELTA_HOLDS
            )
            spec_of = parametric_spec(models[role]) or markov_spec(
                models[role]
            )
            assert spec_of is not None  # a varied model is parametric
            names = spec_of.names
            g = np.array(
                [
                    derivative(item.members, lever(role=role, name=names[p]))
                    for p in positions
                ]
            )
            part = part + np.einsum("it,ij,jt->t", g, covariance, g)
        parts.append(part)
    for i in sorted(groups):
        group = rbd.ccf_groups[i]
        names, _, covariance, _ = varied_ccf_parameters(group, groups[i][1])
        key = (tuple(group.members),)
        g = np.array([derivative(key, f"ccf_{n}") for n in names])
        parts.append(np.einsum("it,ij,jt->t", g, covariance, g))
    return parts


def sobol(
    quantity: Callable[[List[Dict[Any, list]]], np.ndarray],
    drawn: List[Dict[Any, list]],
    n: int,
) -> Tuple[list, list, np.ndarray]:
    """Each input's first-order and total Sobol indices (Jansen's
    estimators, 1999), and the quantity's variance, from two independent
    sets of ``n`` draws and one more set for each input with it taken from
    the second. ``drawn``: for each input, its models by what they are of,
    the two sets one after the other. ``quantity``: its value for each of
    one set's draws, a row each."""

    def half(second: bool) -> List[Dict[Any, list]]:
        return [
            {of: m[n:] if second else m[:n] for of, m in by.items()}
            for by in drawn
        ]

    a, b = half(False), half(True)
    y_a, y_b = quantity(a), quantity(b)
    variance = np.var(np.concatenate([y_a, y_b]), axis=0, ddof=1)

    def share(gap: np.ndarray) -> np.ndarray:
        return 0.5 * np.mean(gap**2, axis=0) / variance

    first, total = [], []
    for k in range(len(drawn)):
        y_ab = quantity([*a[:k], b[k], *a[k + 1 :]])  # noqa: E203
        # The second set and the mixed one share only this input, the first
        # and the mixed one all but it.
        with np.errstate(divide="ignore", invalid="ignore"):
            first.append(
                np.where(variance > 0.0, 1.0 - share(y_b - y_ab), np.nan)
            )
            total.append(np.where(variance > 0.0, share(y_a - y_ab), np.nan))
    return first, total, variance


#: Why a range over time is refused of what takes long to follow.
_AFRESH = (
    "how far its lives and repairs have gone would be followed afresh for "
    "each draw of them, which may take up to a minute each time. Draw other "
    "components' models alone, or ask for the long run "
    "(mean_availability_uncertainty)."
)


def _require_quick(rbd, uncertainty) -> None:
    """Raise if a draw changes a component whose values over time take long
    to follow (``_curves.slow_over_time``), or the diagram's own are refused
    (which is then why)."""
    from . import _curves, routes

    if not _curves.slow_over_time(rbd):
        return
    own = _curves._over_time(rbd)
    if own.route == routes.REFUSED:
        raise NotImplementedError(own.reason)
    together = _curves.worn_together(rbd)
    for item in sources(rbd, uncertainty)[0]:
        for node in item.members:
            if node in together or _curves.followed_in_stages(rbd, node):
                raise NotImplementedError(f"Component {node!r}: {_AFRESH}")


def _uncertainty(
    rbd, of: str, x, uncertainty, n_draws, seed, sampling, state
) -> UncertaintyResult:
    """The quantity ``of`` over draws of the uncertain models (see
    ``_repairable_uncertainty``), as an ``UncertaintyResult``."""
    from repyability.rbd import _repairable_uncertainty as drawn

    drawn.check(rbd, of, x, state)
    if x is not None:
        _require_quick(rbd, uncertainty)
    # Over time, every draw's diagram shares the curves of the
    # components no input draws.
    with rbd._keeping_curves():
        # The diagram's own value first: what it refuses, every draw
        # would.
        nominal = drawn.value(rbd, of, x, state)
        inputs, groups = drawn.sources(rbd, uncertainty)
        models, group_models = drawn.draws(
            rbd, inputs, groups, n_draws, seed, sampling
        )
        samples = drawn.samples(
            rbd, of, x, state, inputs, models, group_models, n_draws
        )
    kind = drawn.band_of(rbd, inputs, groups)
    if x is None or np.ndim(x) == 0:
        return UncertaintyResult(
            samples=samples[:, 0],
            nominal=float(nominal[0]),
            n_draws=n_draws,
            band=kind,
        )
    return UncertaintyResult(
        samples=samples, nominal=nominal, n_draws=n_draws, band=kind
    )


def mean_availability_uncertainty(
    rbd,
    uncertainty: Optional[Dict[Hashable, Any]],
    *,
    n_draws: int,
    seed,
    sampling: str,
) -> UncertaintyResult:
    """See ``RepairableRBD.mean_availability_uncertainty``."""
    return _uncertainty(
        rbd,
        "mean_availability",
        None,
        uncertainty,
        n_draws,
        seed,
        sampling,
        None,
    )


def point_availability_uncertainty(
    rbd,
    x,
    uncertainty: Optional[Dict[Hashable, Any]],
    *,
    n_draws: int,
    seed,
    sampling: str,
    state,
) -> UncertaintyResult:
    """See ``RepairableRBD.point_availability_uncertainty``."""
    return _uncertainty(
        rbd,
        "point_availability",
        x,
        uncertainty,
        n_draws,
        seed,
        sampling,
        state,
    )


def mission_availability_uncertainty(
    rbd,
    t,
    uncertainty: Optional[Dict[Hashable, Any]],
    *,
    n_draws: int,
    seed,
    sampling: str,
    state,
) -> UncertaintyResult:
    """See ``RepairableRBD.mission_availability_uncertainty``."""
    return _uncertainty(
        rbd,
        "mission_availability",
        t,
        uncertainty,
        n_draws,
        seed,
        sampling,
        state,
    )


def expected_cost_rate_uncertainty(
    rbd,
    uncertainty: Optional[Dict[Hashable, Any]],
    *,
    n_draws: int,
    seed,
    sampling: str,
) -> UncertaintyResult:
    """See ``RepairableRBD.expected_cost_rate_uncertainty``."""
    return _uncertainty(
        rbd,
        "expected_cost_rate",
        None,
        uncertainty,
        n_draws,
        seed,
        sampling,
        None,
    )


def uncertainty_importance(
    rbd,
    x,
    uncertainty: Optional[Dict[Hashable, Any]],
    *,
    of: str,
    method: str,
    n_draws: int,
    seed,
    sampling: str,
    rel_step: Optional[float],
    state,
) -> UncertaintyImportance:
    """See ``RepairableRBD.uncertainty_importance``."""
    from repyability.rbd import _repairable_uncertainty as drawn

    # parameter_sensitivity's name for the cost rate is taken too (#232).
    of = drawn.QUANTITY_NAMES.get(of, of) if isinstance(of, str) else of
    drawn.check(rbd, of, x, state)
    if method == "sobol" and x is not None:
        _require_quick(rbd, uncertainty)
    return importance(
        rbd,
        x,
        uncertainty,
        method,
        parts=lambda inputs, groups: drawn.delta(
            rbd, of, x, state, inputs, groups, rel_step
        ),
        quantity=lambda inputs, models, group_models: drawn.samples(
            rbd, of, x, state, inputs, models, group_models, n_draws
        ),
        n_draws=n_draws,
        seed=seed,
        sampling=sampling,
    )


def importance(
    rbd,
    x,
    uncertainty: Optional[Dict[Hashable, Any]],
    method: str,
    *,
    parts: Callable[[List[Source], Dict[int, Any]], list],
    quantity: Callable[[List[Source], list, list], np.ndarray],
    n_draws: int,
    seed,
    sampling: str,
) -> UncertaintyImportance:
    """Each uncertain input's share of a quantity's variance, at ``x``
    (None, a number or an array): by the delta method from each one's
    part of it (``parts(inputs, groups)``, ``delta``'s), or by Sobol
    indices from its value for each of ``n_draws`` draws
    (``quantity(inputs, models, group_models)``, a row each)."""
    one_of("method", method, ("delta", "sobol"))
    inputs, groups = sources(rbd, uncertainty)
    return shares(
        x,
        [item.key for item in inputs],
        {i: key for i, (key, _) in groups.items()},
        method,
        parts=lambda: parts(inputs, groups),
        drawn=lambda: draws(
            rbd, inputs, groups, n_draws, seed, sampling, True
        ),
        quantity=partial(quantity, inputs),
        n_draws=n_draws,
    )


def shares(
    x,
    keys: List[Hashable],
    groups: Dict[int, Hashable],
    method: str,
    *,
    parts: Callable[[], list],
    drawn: Callable[[], Tuple[List[Dict[Any, list]], list]],
    quantity: Callable[[list, list], np.ndarray],
    n_draws: int,
) -> UncertaintyImportance:
    """``importance`` of inputs known by their ``keys``, and of the
    common-cause ``groups`` whose models are uncertain by theirs (by their
    index). ``drawn()``: two sets of ``n_draws`` draws, one after the other,
    as ``draws`` gives them; and ``quantity(models, group_models)`` takes one
    set so."""
    keys = [*keys, *(groups[i] for i in sorted(groups))]
    if method == "delta":
        found = parts()
        variance = np.sum(found, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            each = [
                np.where(variance > 0.0, part / variance, np.nan)
                for part in found
            ]
        firsts, totals = each, each
    else:
        models, group_models = drawn()
        count = len(models)

        def value(each: List[Dict[Any, list]]) -> np.ndarray:
            of_groups: list = [None] * len(group_models)
            for i, by in zip(sorted(groups), each[count:]):
                of_groups[i] = by[i]
            return quantity(each[:count], of_groups)

        firsts, totals, variance = sobol(
            value,
            [*models, *({i: group_models[i]} for i in sorted(groups))],
            n_draws,
        )
    scalar = x is None or np.ndim(x) == 0

    def shaped(values):
        values = np.asarray(values, dtype=float).reshape(-1)
        if scalar:
            return float(values[0])
        return values.reshape(np.shape(x))

    return UncertaintyImportance(
        method=method,
        variance=shaped(variance),
        first_order={key: shaped(v) for key, v in zip(keys, firsts)},
        total={key: shaped(v) for key, v in zip(keys, totals)},
    )


class LeverDerivatives:
    """The derivatives of ``quantity(diagram)`` in the levers of ``rbd``,
    as ``parameter_sensitivity`` gives its own (``get(key)``, a mapping of
    lever names to derivatives), each worked out when it is asked for, as
    ``parameter_sensitivity`` takes a slope (``_sensitivity._change``), from
    ``rel_step``, its first step."""

    def __init__(self, rbd, quantity, rel_step: Optional[float] = None):
        from . import _sensitivity, _slopes

        self._rbd = rbd
        self._quantity = quantity
        self._first = _slopes.first_step(rel_step)
        self._levers: Dict[Any, Dict[str, Any]] = {}
        for lever in _sensitivity._levers_of(rbd):
            self._levers.setdefault(lever.key, {})[lever.name] = lever
        self._base = quantity(rbd)

    def get(self, key, default=None):
        if key not in self._levers:
            return default if default is not None else {}
        return _OneKey(self, self._levers[key])

    def derivative(self, lever) -> np.ndarray:
        from . import _sensitivity, _slopes
        from ._model_utils import nudging

        start, staged = _sensitivity._followed_alike(
            self._rbd, lever, self._first, False, True
        )

        def at(value):
            changed = _sensitivity._rebuilt(start, lever, value)
            if changed is None:
                return None
            try:
                return self._quantity(changed)
            except (ValueError, NotImplementedError):
                return None

        base = self._base
        if staged:
            # (Followed as those with the lever moved are.)
            with nudging():
                base = at(lever.value)
            if base is None:
                base = np.full_like(self._base, np.nan)
        slope = _sensitivity._change(at, lever, base, self._first)
        _slopes.warn_undefined({lever.key: {lever.name: slope}})
        return slope


class _OneKey(Mapping):
    """One key's levers, their derivatives worked out when read."""

    def __init__(self, owner: LeverDerivatives, levers: dict):
        self._owner = owner
        self._levers = levers
        self._found: Dict[str, Any] = {}

    def __contains__(self, name):
        return name in self._levers

    def __getitem__(self, name):
        if name not in self._found:
            self._found[name] = self._owner.derivative(self._levers[name])
        return self._found[name]

    def __iter__(self):
        return iter(self._levers)

    def __len__(self):
        return len(self._levers)


def held_fixed(rbd, inputs: List[Source], groups) -> List[Dict[str, Any]]:
    """The models every draw keeps as they are: each component's role
    with a model that no input draws, and each common-cause group whose
    model is not drawn (role ``"ccf"``, under its members)."""
    drawn = {
        (node, role)
        for item in inputs
        for node in item.members
        for role in item.specs
    }
    out: List[Dict[str, Any]] = []
    for node in rbd.components:
        if _spec(rbd, node) is None:
            continue
        for role, model in _models(rbd, node).items():
            if model is not None and (node, role) not in drawn:
                out.append({"node": node, "role": role})
    for i, group in enumerate(rbd.ccf_groups):
        if i not in groups:
            out.append({"node": tuple(group.members), "role": "ccf"})
    return out


def expected_npv_uncertainty(
    rbd, horizon, uncertainty: Optional[Dict[Hashable, Any]], **options
) -> NPVUncertainty:
    """See ``RepairableRBD.expected_npv_uncertainty``: ``options``, its
    own and the arguments of ``expected_npv``. Every draw's diagram, and
    each rebuilt with a lever moved for the shares, shares the curves of
    the components it leaves as they are. The offset fits with no finite
    maximum its draws and shares take are said in one warning
    (``uncertainty.gathered``)."""
    with rbd._keeping_curves():
        return gathered(
            lambda: _npv_uncertainty(rbd, horizon, uncertainty, **options)
        )


def _npv_uncertainty(
    rbd,
    horizon,
    uncertainty: Optional[Dict[Hashable, Any]],
    *,
    n_draws: int,
    seed,
    sampling: str,
    shares: bool,
    **valued,
) -> NPVUncertainty:
    """``expected_npv_uncertainty``: ``valued``, the arguments of
    ``expected_npv``."""

    def npv(diagram) -> np.ndarray:
        return np.array([diagram.expected_npv(horizon, **valued).npv])

    if not isinstance(shares, (bool, np.bool_)):
        raise TypeError(
            "shares must be True or False (whether to split the NPV's "
            f"variance among the inputs); got {shares!r}."
        )
    refuse_in_draws(valued["state"], OWN_MODEL)
    _require_quick(rbd, uncertainty)
    # The diagram's own value first: what it refuses, every draw would.
    nominal = rbd.expected_npv(horizon, **valued)
    inputs, groups = sources(rbd, uncertainty)
    models, group_models = draws(rbd, inputs, groups, n_draws, seed, sampling)
    values = np.array(
        [
            npv(build(rbd, inputs, models, group_models, i))[0]
            for i in range(n_draws)
        ]
    )
    keys = [item.key for item in inputs] + [
        groups[i][0] for i in sorted(groups)
    ]
    split: Dict[Hashable, float] = {}
    variance = None
    if shares:
        parts = delta(
            rbd,
            "expected_npv",
            None,
            None,
            inputs,
            groups,
            derivatives=LeverDerivatives(rbd, npv),
            held=NPV_SHARES_HOLD,
            instead=NPV_SHARES_INSTEAD,
        )
        variance = float(np.sum(parts))
        split = {
            key: (float(part[0]) / variance if variance > 0.0 else np.nan)
            for key, part in zip(keys, parts)
        }
    return NPVUncertainty(
        samples=values,
        nominal=float(nominal.npv),
        n_draws=n_draws,
        band=band_of(rbd, inputs, groups),
        horizon=float(nominal.horizon),
        discount_rate=float(nominal.discount_rate),
        value_rate=float(nominal.value_rate),
        variance_shares=split,
        delta_variance=variance,
        held_fixed=held_fixed(rbd, inputs, groups),
    )
