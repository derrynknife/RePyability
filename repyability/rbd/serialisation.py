"""(De)serialisation of RBDs and their node models to plain dicts / JSON.

An RBD only existed as Python code; this module round-trips it to a
JSON-friendly structure so it can be saved, loaded, shared and version
controlled (e.g. by the Reliafy app).

Design notes
------------
- Node identity is preserved through JSON. Node names may be ints or strings,
  but JSON object keys are always strings, so the per-node collections
  (reliabilities, components, k, capacity) are serialised as *lists of
  entries* (``{"node": n, ...}``) rather than dicts keyed by node.
- The constructor inputs are captured verbatim at construction time and
  serialised, so ``from_dict(rbd.to_dict())`` simply reconstructs the RBD by
  calling its constructor again — faithful even for repeated nodes (whose
  graph is collapsed after construction).
- Node models are serialised structurally: surpyval's parametric models in
  its own format, ``model.to_dict()``, loaded with
  ``surpyval.from_dict``, so everything surpyval keeps (an offset, ``p``,
  ``f0``, a fit's covariance) round-trips; the RePyability wrappers
  (standby, degrading, repeated, NonRepairable) recursively; nested RBDs via
  their own
  ``to_dict``. Files from before 0.10.0, which saved a parametric model as
  ``(dist name, params, extras)``, still load.
"""

import json
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

import numpy as np

from repyability._version import __version__
from repyability.non_repairable import NonRepairable
from repyability.rbd import _usage
from repyability.rbd._bayesian_life import PosteriorPredictive, as_life
from repyability.rbd._degradation import is_degradation
from repyability.rbd._demands import LifeWithDemands
from repyability.rbd._from_zero import from_zero
from repyability.rbd._model_utils import (
    by_functions,
    distribution_name,
    is_mixture,
)
from repyability.rbd._processes import COX_LEWIS_LIFE, cox_lewis_life
from repyability.rbd._repair_delay import DelayedRepair
from repyability.rbd._usage import is_life_at_usage
from repyability.rbd.degrading_node import DegradingNode
from repyability.rbd.helper_classes import (
    PerfectReliability,
    PerfectUnreliability,
)
from repyability.rbd.joint_node import JointNode, as_node
from repyability.rbd.load_sharing_node import LoadSharingModel
from repyability.rbd.markov_node import MarkovComponent
from repyability.rbd.rbd import RBD
from repyability.rbd.regression_node import RegressionNode
from repyability.rbd.repeated_node import PARALLEL, RepeatedNode
from repyability.rbd.repeated_standby_node import RepeatedStandbyNode
from repyability.rbd.standby_node import StandbyModel
from repyability.utils.checks import is_number

#: Whether every model must load back as the class it is (see
#: ``exactly``).
_EXACT: ContextVar[bool] = ContextVar("exact", default=False)

#: The class each kind of saved RePyability node wrapper loads as.
_WRAPPERS = {
    "degrading": DegradingNode,
    "standby": StandbyModel,
    "repeated_standby": RepeatedStandbyNode,
    "repeated_node": RepeatedNode,
    "non_repairable": NonRepairable,
    "regression_node": RegressionNode,
    "joint_node": JointNode,
    "posterior_predictive": PosteriorPredictive,
    "load_sharing": LoadSharingModel,
    "markov": MarkovComponent,
}


@contextmanager
def exactly():
    """Save so that every model loads back as the class it is: a model of
    a subclass (of a surpyval distribution, or of a RePyability node
    wrapper), which saves as the class it extends and would load without
    what the subclass changes, raises ``NotImplementedError``. A shard
    (see ``repyability.rbd.shards``), which a worker must simulate as the
    system itself, saves its system so."""
    token = _EXACT.set(True)
    try:
        yield
    finally:
        _EXACT.reset(token)


def _check_exact(model: Any, saved: dict) -> None:
    """Under ``exactly``: refuse a model that would load back as another
    class than its own."""
    import surpyval

    kind = saved["kind"]
    pairs = []
    if kind == "surpyval":
        # (Given to a diagram, as this one was: cut at 0 if it needs be.)
        loaded = from_zero(surpyval.from_dict(saved["model"]))
        pairs.append((model, type(loaded)))
    elif kind in _WRAPPERS:
        pairs.append((model, _WRAPPERS[kind]))
    if kind == "load_sharing":
        pairs.extend(
            (unit, type(surpyval.from_dict(unit_saved)))
            for unit, unit_saved in zip(model.models, saved["models"])
        )
    for item, loads_as in pairs:
        if type(item) is not loads_as:
            package = loads_as.__module__.split(".")[0]
            raise NotImplementedError(
                f"a node model of type {type(item).__name__} saves as "
                f"{package}'s {loads_as.__name__}, and would load without "
                "what it changes"
            )


def serialise_model(model: Any) -> dict:
    """Serialise a node model to a JSON-friendly dict."""
    saved = _serialise_model(model)
    if _EXACT.get():
        _check_exact(model, saved)
    return saved


def _serialise_model(model: Any) -> dict:
    if model is PerfectReliability:
        return {"kind": "perfect_reliability"}
    if model is PerfectUnreliability:
        return {"kind": "perfect_unreliability"}
    if isinstance(model, RBD):
        return {"kind": "rbd", "rbd": rbd_to_dict(model)}
    if isinstance(model, MarkovComponent):
        return {"kind": "markov", **model.to_dict()}
    if isinstance(model, DegradingNode):
        # Before StandbyModel, which it extends.
        return {
            "kind": "degrading",
            "stages": [
                {"capacity": capacity, "model": serialise_model(stage)}
                for capacity, stage in model.stages
            ],
        }
    if isinstance(model, StandbyModel):
        return {
            "kind": "standby",
            "reliabilities": [serialise_model(m) for m in model.reliabilities],
            "k": model.k,
            "switching_probability": model.switching_probability,
            "dormancy_factor": model.dormancy_factor,
            # Saved only when a spare may fail to start (#339), so that
            # what earlier versions saved is unchanged.
            **(
                {"start_probability": model.start_probability}
                if not np.all(np.asarray(model.start_probability) == 1.0)
                else {}
            ),
        }
    if isinstance(model, RepeatedStandbyNode):
        return {
            "kind": "repeated_standby",
            "model": serialise_model(model.model),
            "repeats": model.repeats,
            "switching_probability": model.switching_probability,
        }
    if isinstance(model, RepeatedNode):
        return {
            "kind": "repeated_node",
            "model": serialise_model(model.model),
            "repeats": model.repeats,
            "repeated_kind": (
                "parallel" if model.kind == PARALLEL else "series"
            ),
        }
    if isinstance(model, NonRepairable):
        out = {
            "kind": "non_repairable",
            "reliability": serialise_model(model.reliability),
            "time_to_replace": serialise_model(model.time_to_replace),
        }
        # The prices at opportunities, where given (an Opportunity key
        # saved by its name, which the policies match it by too).
        if model.opportunity_cost is not None:
            out["opportunity_cost"] = model.opportunity_cost
        if model.job_duration is not None:
            out["job_duration"] = model.job_duration
        if model.opportunity_costs:
            out["opportunity_costs"] = {
                getattr(k, "name", k): v
                for k, v in model.opportunity_costs.items()
            }
        return out
    if isinstance(model, RegressionNode):
        return {"kind": "regression_node", **model.to_dict()}
    if isinstance(as_node(model), JointNode):
        # A joint model's unit (or its prediction, which loads as one):
        # the model in surpyval's format and the unit's inputs.
        return {"kind": "joint_node", **as_node(model).to_dict()}
    if isinstance(as_life(model), PosteriorPredictive):
        # A Bayesian fit (or its posterior predictive, which it loads as):
        # the fit in surpyval's format, its posterior whole.
        return {"kind": "posterior_predictive", **as_life(model).to_dict()}
    if isinstance(model, DelayedRepair):
        return _serialise_delayed(model.delay, model.repair)
    if isinstance(model, LifeWithDemands):
        # A life with a demand mode beside it: the life's saved form, the
        # demands' rate and probability.
        return {"kind": "life_with_demands", **model.to_dict()}
    if is_life_at_usage(model):
        # surpyval's life at a usage rate: its model in surpyval's format
        # and the rate.
        return {"kind": "life_at_usage", **_usage.to_dict(model)}
    if isinstance(model, LoadSharingModel):
        return {
            "kind": "load_sharing",
            "models": [m.to_dict() for m in model.models],
            "load": model.load,
            "k": model.k,
        }
    if type(model).__name__ == "LifeAtCovariates" and by_functions(model):
        # A regression at one unit's covariates (#93), a view with no
        # to_dict of its own: the regression in surpyval's format and the
        # row, which surpyval's at() binds again.
        return {
            "kind": "life_at_covariates",
            "regression": model.regression.to_dict(),
            **_saved_row(model.Z),
        }
    if (
        distribution_name(model) is not None
        or is_mixture(model)
        or is_degradation(model)
        or (by_functions(model) and callable(getattr(model, "to_dict", None)))
    ):
        # surpyval's own format: everything surpyval keeps (an offset, p,
        # f0, a fit's covariance, a mixture's components) round-trips,
        # whatever it adds later.
        return {"kind": "surpyval", "model": model.to_dict()}
    raise NotImplementedError(
        f"Cannot serialise a node model of type {type(model).__name__}. "
        "Only surpyval's models with a to_dict (or a regression's "
        "at(Z)), the "
        "RePyability node wrappers (standby, degrading, Markov, repeated, "
        "NonRepairable, load-sharing, regression, joint, posterior "
        "predictive), surpyval's life at a usage rate, perfect "
        "reliability/unreliability and nested RBDs are supported: give one "
        "of those, or keep the diagram in Python (pickle)."
    )


def _saved_row(Z: Any) -> dict:
    """A regression's covariate row as JSON: a DataFrame's columns (a
    model fitted with ``fit_from_df``), or the row's numbers."""
    columns = getattr(Z, "columns", None)
    if columns is not None:
        return {"Z": Z.to_dict(orient="list")}
    return {"Z": np.asarray(Z, dtype=float).tolist()}


def _loaded_row(d: dict) -> Any:
    """The covariate row ``_saved_row`` saved."""
    Z = d["Z"]
    if isinstance(Z, dict):
        import pandas as pd  # type: ignore[import-untyped]

        return pd.DataFrame(Z)
    return np.asarray(Z, dtype=float)


def deserialise_model(d: dict) -> Any:
    """Reconstruct a node model from :func:`serialise_model`'s output."""
    import surpyval

    kind = d["kind"]
    if kind == "perfect_reliability":
        return PerfectReliability
    if kind == "perfect_unreliability":
        return PerfectUnreliability
    if kind == "surpyval":
        if d["model"].get("distribution") == COX_LEWIS_LIFE:
            # A Cox-Lewis process's life (see _processes): registered in
            # surpyval before it can be loaded by its name.
            cox_lewis_life()
        return surpyval.from_dict(d["model"])
    if kind == "markov":
        return MarkovComponent.from_dict(d)
    if kind == "degrading":
        return DegradingNode(
            [
                (stage["capacity"], deserialise_model(stage["model"]))
                for stage in d["stages"]
            ]
        )
    if kind == "parametric":
        # The format before 0.10.0: a distribution's name, parameters and
        # any offset, p and f0 ("extras", since 0.9.0). p is the
        # limited-failure proportion, surpyval's lfp_p.
        cls = getattr(surpyval, d["dist"])
        extras = dict(d.get("extras", {}))
        if "p" in extras:
            extras["lfp_p"] = extras.pop("p")
        return cls.from_params(d["params"], **extras)
    if kind == "rbd":
        return rbd_from_dict(d["rbd"])
    if kind == "standby":
        return StandbyModel(
            [deserialise_model(m) for m in d["reliabilities"]],
            k=d["k"],
            switching_probability=d.get("switching_probability", 1.0),
            dormancy_factor=d.get("dormancy_factor", 0.0),
            start_probability=d.get("start_probability", 1.0),
        )
    if kind == "repeated_standby":
        return RepeatedStandbyNode(
            deserialise_model(d["model"]),
            d["repeats"],
            switching_probability=d.get("switching_probability", 1.0),
        )
    if kind == "repeated_node":
        return RepeatedNode(
            deserialise_model(d["model"]),
            d["repeats"],
            d["repeated_kind"],
        )
    if kind == "non_repairable":
        return NonRepairable(
            deserialise_model(d["reliability"]),
            deserialise_model(d["time_to_replace"]),
            opportunity_cost=d.get("opportunity_cost"),
            job_duration=d.get("job_duration"),
            opportunity_costs=d.get("opportunity_costs"),
        )
    if kind == "regression_node":
        return RegressionNode.from_dict(d)
    if kind == "joint_node":
        return JointNode.from_dict(d)
    if kind == "posterior_predictive":
        return PosteriorPredictive.from_dict(d)
    if kind == "life_at_covariates":
        return surpyval.from_dict(d["regression"]).at(_loaded_row(d))
    if kind == "life_at_usage":
        return _usage.from_dict(d)
    if kind == "life_with_demands":
        return LifeWithDemands.from_dict(d)
    if kind == "delayed_repair":
        return DelayedRepair(
            deserialise_model(d["delay"]), deserialise_model(d["repair"])
        )
    if kind == "load_sharing":
        return LoadSharingModel(
            [surpyval.from_dict(md) for md in d["models"]],
            load=d["load"],
            k=d["k"],
        )
    raise ValueError(f"Unknown model kind {kind!r}.")


def _node_name(name: Any) -> Any:
    """A node name as read back from a document.

    JSON has no tuples, so a tuple node name comes back as a list. Node names
    are hashable and a list is not, so any list must have been a tuple.
    """
    if isinstance(name, list):
        return tuple(_node_name(part) for part in name)
    return name


def _serialise_reliability_value(node, value, all_nodes) -> dict:
    # A repeated node's value is the name of the node it repeats, not a model.
    if value in all_nodes:
        return {"kind": "repeat_of", "node": value}
    return serialise_model(value)


def _deserialise_reliability_value(d: dict) -> Any:
    if d.get("kind") == "repeat_of":
        return _node_name(d["node"])
    return deserialise_model(d)


def _serialise_time(time) -> Any:
    """A time a spec gives: ``"instant"``, a number (a fixed time) or a
    model."""
    if isinstance(time, str):
        return "instant"
    return float(time) if is_number(time) else serialise_model(time)


def _deserialise_time(d) -> Any:
    return deserialise_model(d) if isinstance(d, dict) else d


def _serialise_delayed(delay, repair) -> dict:
    """A repair and the delay before it (``"repair_delay"``)."""
    return {
        "kind": "delayed_repair",
        "delay": _serialise_time(delay),
        "repair": _serialise_time(repair),
    }


def _serialise_component(value) -> dict:
    # RepairableRBD components: a {reliability, repairability} spec (which may
    # also carry cost fields), a NonRepairable, or a nested RepairableRBD.
    if isinstance(value, dict):
        from repyability.rbd.repairable_rbd import RepairableRBD

        out: dict[str, Any] = {
            "kind": "component_spec",
            "reliability": serialise_model(value["reliability"]),
        }
        # A junction's spec may give no repair (#232).
        if "repairability" in value:
            repair, delay = value["repairability"], value.get("repair_delay")
            # A repair after a delay of its own is saved in its place under
            # a kind of its own, which a release that has no delays refuses
            # rather than leave the delay out.
            out["repairability"] = (
                _serialise_time(repair)
                if delay is None
                else _serialise_delayed(delay, repair)
            )
        for key in RepairableRBD.COST_KEYS:
            cost = value.get(key)
            if hasattr(cost, "qf"):
                # A per-failure cost may be a distribution of the cost.
                out[key] = serialise_model(cost)
            elif cost:
                out[key] = float(cost)
        if value.get("acquisition_cost"):
            out["acquisition_cost"] = float(value["acquisition_cost"])
        if value.get("priority"):
            out["priority"] = float(value["priority"])
        if value.get("group") is not None:
            # A maintenance group's name, as a node's is.
            out["group"] = value["group"]
        repair = value.get("repair")
        if isinstance(repair, dict) and repair.get("model") == "process":
            # Repaired by a fitted renewal process's own rule: saved as
            # the fitted model given as the reliability, which loads as
            # it was built (see _processes.as_spec).
            out["reliability"] = {
                "kind": "surpyval",
                "model": repair["process"].to_dict(),
            }
        elif repair is not None:
            # Imperfect repair: the model's name and its restoration factor.
            out["repair"] = {
                "model": value["repair"]["model"],
                "q": float(value["repair"]["q"]),
            }
        if value.get("replace_after") is not None:
            out["replace_after"] = int(value["replace_after"])
        if value.get("demand_rate") is not None:
            out["demand_rate"] = float(value["demand_rate"])
        if value.get("demand_times") is not None:
            out["demand_times"] = [
                float(t) for t in np.ravel(value["demand_times"])
            ]
        if value.get("demand_plan") is not None:
            out["demand_plan"] = _demand_plan_dict(value["demand_plan"])
        if value.get("demand") is not None:
            # A demand mode beside the life: its probability, and its
            # rate, set times or plan.
            demand = dict(value["demand"])
            out["demand"] = {
                key: float(demand[key])
                for key in ("probability", "rate")
                if demand.get(key) is not None
            }
            if demand.get("times") is not None:
                out["demand"]["times"] = [
                    float(t) for t in np.ravel(demand["times"])
                ]
            if demand.get("plan") is not None:
                out["demand"]["plan"] = _demand_plan_dict(demand["plan"])
        if value.get("demand_basis") is not None:
            out["demand_basis"] = str(value["demand_basis"])
        if value.get("duty") is not None:
            duty = value["duty"]
            # A share, or a duty plan that changes over time (its dict).
            out["duty"] = (
                float(duty) if is_number(duty) else _duty_plan_dict(duty)
            )
        if value.get("covariates") is not None:
            from repyability.rbd._covariate_schedule import schedule_to_dict

            out["covariates"] = schedule_to_dict(value["covariates"])
        for key in ("preventive", "inspection"):
            if value.get(key) is not None:
                out[key] = _serialise_schedule(value[key])
        if value.get("upgrade") is not None:
            # An upgrade: its time, the new life, the capital cost, and
            # whether the unit in service then is replaced.
            upgrade = value["upgrade"]
            out["upgrade"] = {
                "at": float(upgrade["at"]),
                "reliability": serialise_model(upgrade["reliability"]),
            }
            if upgrade.get("cost"):
                out["upgrade"]["cost"] = float(upgrade["cost"])
            if upgrade.get("replace_in_service") is not None:
                out["upgrade"]["replace_in_service"] = bool(
                    upgrade["replace_in_service"]
                )
        if value.get("spares") is not None:
            # Its shelf of spares: numbers, and whether repairs take one.
            spares = value["spares"]
            out["spares"] = {
                "stock": int(spares["stock"]),
                "lead_time": float(spares["lead_time"]),
            }
            if spares.get("repairs") is not None:
                out["spares"]["repairs"] = bool(spares["repairs"])
        for key in ("salvage", "escalation", "retire_at"):
            # The unit's own money: numbers (a salvage by age is a
            # function, which is not saved).
            own = value.get(key)
            if own is None:
                continue
            if callable(own):
                raise NotImplementedError(
                    f"Cannot save a {key!r} given as a function (a salvage "
                    "by age): save the diagram with the salvage as a "
                    "number, or without it, and give the function again."
                )
            out[key] = float(own)
        for key in ("standby", "load_sharing", "identical"):
            if value.get(key) is not None:
                # A group of units: numbers only.
                out[key] = {
                    name: (
                        float(number) if isinstance(number, float) else number
                    )
                    for name, number in value[key].items()
                }
        return out
    return serialise_model(value)


def _serialise_schedule(spec: dict) -> dict:
    # A component's preventive-maintenance or inspection schedule: the
    # interval (and policy, and a condition policy's threshold or level) as
    # they are, the duration ("instant", a number or a model) and the costs
    # (each a number or a distribution).
    if spec.get("policy") == "calendar":
        raise NotImplementedError(
            "Cannot save a 'calendar' preventive policy: a CalendarPolicy "
            "is worked out from its part and calendar, not saved. Save the "
            "diagram without it, and work the policy out again."
        )
    out: dict[str, Any] = {}
    if spec.get("shutdown") is not None:
        # Done at a shutdown, whose calendar and duration it takes.
        out["shutdown"] = spec["shutdown"]
        if spec.get("older_than") is not None:
            out["older_than"] = float(spec["older_than"])
    elif spec.get("replace_at") is not None:
        # Replaced at the times of a plan, in place of an interval.
        out["replace_at"] = [float(t) for t in spec["replace_at"]]
    elif spec.get("rule") is not None:
        # On a recurrence rule's dates (a unit's plan, before a calendar
        # puts it on its dates), at a clock time.
        from repyability.schedule._meters import clock

        out["rule"] = spec["rule"].to_dict()
        if spec.get("at") is not None:
            when = clock(spec["at"], "at")
            out["at"] = when.strftime("%H:%M:%S" if when.second else "%H:%M")
    else:
        out["interval"] = float(spec["interval"])
    if spec.get("basis") is not None:
        # What its times are counted in, as given: they are kept in it.
        out["basis"] = spec["basis"]
    if "policy" in spec:
        out["policy"] = spec["policy"]
    if spec.get("threshold") is not None:
        out["threshold"] = float(spec["threshold"])
    if spec.get("level") is not None:
        out["level"] = float(spec["level"])
    if spec.get("opportunity") is not None:
        out["opportunity"] = float(spec["opportunity"])
    # An inspection's offset, coverage and full tests, when given (so a
    # file without them is unchanged).
    for key in ("offset", "coverage", "full_test"):
        if spec.get(key) is not None:
            out[key] = float(spec[key])
    if spec.get("shutdown") is None:
        out["duration"] = _serialise_time(spec.get("duration", "instant"))
    for key in ("cost", "inspection_cost"):
        cost = spec.get(key)
        if hasattr(cost, "qf"):
            out[key] = serialise_model(cost)
        elif cost:
            out[key] = float(cost)
    if spec.get("restoration") is not None:
        # A task that restores partly: its Kijima model and factor (a
        # fitted process given has been written as these, see
        # _processes.as_spec), the task that replaces and its cost.
        out["restoration"] = {
            "model": spec["restoration"]["model"],
            "q": float(spec["restoration"]["q"]),
        }
    if spec.get("restore_to") is not None:
        out["restore_to"] = float(spec["restore_to"])
    if spec.get("replace_every") is not None:
        out["replace_every"] = int(spec["replace_every"])
    cost = spec.get("replacement_cost")
    if hasattr(cost, "qf"):
        out["replacement_cost"] = serialise_model(cost)
    elif cost is not None:
        # Kept at 0 too: a replacement then costs nothing, not the task's
        # cost.
        out["replacement_cost"] = float(cost)
    return out


def _deserialise_schedule(d: dict) -> dict:
    out = dict(d)
    if "shutdown" in d:
        out["shutdown"] = _node_name(d["shutdown"])
    if "rule" in d:
        from repyability.schedule._recurrence import Recurrence

        out["rule"] = Recurrence.from_dict(d["rule"])
    if "duration" in d:
        out["duration"] = _deserialise_time(d["duration"])
    if "restoration" in d:
        out["restoration"] = dict(d["restoration"])
    for key in ("cost", "inspection_cost", "replacement_cost"):
        if isinstance(d.get(key), dict):
            out[key] = deserialise_model(d[key])
    return out


def _deserialise_component(d: dict) -> Any:
    if d.get("kind") == "component_spec":
        from repyability.rbd.repairable_rbd import RepairableRBD

        out: Any = {"reliability": deserialise_model(d["reliability"])}
        if "repairability" in d:
            repair = d["repairability"]
            if isinstance(repair, dict) and repair["kind"] == "delayed_repair":
                out["repair_delay"] = _deserialise_time(repair["delay"])
                repair = repair["repair"]
            out["repairability"] = _deserialise_time(repair)
        for key in RepairableRBD.COST_KEYS:
            if key in d:
                cost = d[key]
                out[key] = (
                    deserialise_model(cost) if isinstance(cost, dict) else cost
                )
        if "acquisition_cost" in d:
            out["acquisition_cost"] = d["acquisition_cost"]
        if "priority" in d:
            out["priority"] = d["priority"]
        if "group" in d:
            out["group"] = _node_name(d["group"])
        if "repair" in d:
            out["repair"] = dict(d["repair"])
        if "replace_after" in d:
            out["replace_after"] = d["replace_after"]
        for key in ("demand_rate", "demand_basis"):
            if key in d:
                out[key] = d[key]
        if "demand" in d:
            out["demand"] = dict(d["demand"])
        if "demand_times" in d:
            out["demand_times"] = list(d["demand_times"])
        if "demand_plan" in d:
            out["demand_plan"] = dict(d["demand_plan"])
        if "duty" in d:
            duty = d["duty"]
            if isinstance(duty, dict):
                from repyability.schedule import DutySchedule

                duty = DutySchedule(
                    str(duty.get("unit", "hours")),
                    tuple(float(t) for t in duty["times"]),
                    tuple(float(x) for x in duty["shares"]),
                    duty.get("use"),
                )
            out["duty"] = duty
        if "covariates" in d:
            from repyability.rbd._covariate_schedule import (
                schedule_from_dict,
            )

            out["covariates"] = schedule_from_dict(d["covariates"])
        for key in ("preventive", "inspection"):
            if key in d:
                out[key] = _deserialise_schedule(d[key])
        if "upgrade" in d:
            out["upgrade"] = {
                **d["upgrade"],
                "reliability": deserialise_model(d["upgrade"]["reliability"]),
            }
        for key in ("standby", "load_sharing", "identical", "spares"):
            if key in d:
                out[key] = dict(d[key])
        for key in ("salvage", "escalation", "retire_at"):
            if key in d:
                out[key] = d[key]
        return out
    return deserialise_model(d)


def _k_to_list(k):
    return None if not k else [{"node": n, "k": v} for n, v in k.items()]


def _k_from_list(k_list):
    if not k_list:
        return None
    return {_node_name(e["node"]): e["k"] for e in k_list}


def _group_options(options) -> dict:
    # A maintenance group's options: its set-up cost and whether a system
    # outage is a stop (numbers and booleans only).
    out: dict[str, Any] = {}
    options = options or {}
    if options.get("setup_cost"):
        out["setup_cost"] = float(options["setup_cost"])
    if options.get("system_down"):
        out["system_down"] = True
    return out


def _capacity_to_list(capacity):
    # An unlimited capacity is float("inf"), which json writes as Infinity.
    # A node working at several levels keeps them as [level, probability]
    # pairs: JSON object keys are strings.
    if not capacity:
        return None
    out = []
    for n, v in capacity.items():
        if isinstance(v, dict):
            levels = [[float(level), float(p)] for level, p in v.items()]
            out.append({"node": n, "levels": levels})
        else:
            out.append({"node": n, "capacity": float(v)})
    return out


def _capacity_from_list(capacity_list):
    if not capacity_list:
        return None
    return {
        _node_name(e["node"]): (
            {level: p for level, p in e["levels"]}
            if "levels" in e
            else e["capacity"]
        )
        for e in capacity_list
    }


def _ccf_to_list(ccf_groups):
    from repyability.rbd.ccf import MGL, AlphaFactor, BetaFactor, Shocks

    if not ccf_groups:
        return None
    out = []
    for group in ccf_groups:
        if isinstance(group.model, BetaFactor):
            model = {"kind": "beta_factor", "beta": group.model.beta}
        elif isinstance(group.model, MGL):
            model = {"kind": "mgl", "letters": list(group.model.letters)}
        elif isinstance(group.model, AlphaFactor):
            model = {
                "kind": "alpha_factor",
                "alphas": list(group.model.alphas),
                "testing": group.model.testing,
            }
        elif isinstance(group.model, Shocks):
            out.append(
                {
                    "members": list(group.members),
                    "model": {
                        "kind": "shocks",
                        "rate": group.model.rate,
                        "p": group.model.p,
                        "lethal_rate": group.model.lethal_rate,
                    },
                }
            )
            continue
        else:
            raise NotImplementedError(
                f"Cannot serialise CCF model {type(group.model).__name__}: "
                "give the group a BetaFactor, MGL, AlphaFactor or Shocks "
                "model, or keep the diagram in Python (pickle)."
            )
        if group.model.basis != "probability":
            # Saved only when not the default, so older files read as
            # they always have.
            model["basis"] = group.model.basis
        elif isinstance(group.model, (MGL, AlphaFactor)):
            model["shocks"] = group.model.shocks
        out.append({"members": list(group.members), "model": model})
    return out


def _uncertainty_to_list(uncertainty, events, groups) -> list:
    """A fault tree's own ``uncertainty`` (see ``FaultTree``): an entry
    for each key, its ``events`` (or a common-cause group's place among
    ``groups``) and what they are drawn from."""
    from repyability.rbd.ccf import CCFGroup
    from repyability.rbd.uncertainty import names_under

    out = []
    for key, spec in uncertainty.items():
        place = next((i for i, g in enumerate(groups) if key is g), None)
        if place is None:
            names = list(names_under(key, events))
            out.append({"events": names, **_drawn_to_dict(spec)})
        elif isinstance(spec, Mapping):
            out.append({"ccf_group": place, **_drawn_to_dict(spec)})
        else:
            members = groups[place].members
            models = _ccf_to_list([CCFGroup(members, m) for m in spec])
            out.append({"ccf_group": place, "ccf_models": models})
    return out


def _drawn_to_dict(spec) -> dict:
    """What an uncertain input is drawn from, as JSON: its fit,
    distributions over its parameters, a list of models, or any of these
    for each of a repaired event's models (its roles)."""
    if isinstance(spec, str):
        return {"fit": True}
    if not isinstance(spec, Mapping):
        return {"models": [serialise_model(m) for m in spec]}
    if any(isinstance(s, (str, Mapping, Sequence)) for s in spec.values()):
        return {"roles": {r: _drawn_to_dict(s) for r, s in spec.items()}}
    for name, distribution in spec.items():
        if not callable(getattr(distribution, "to_dict", None)):
            raise NotImplementedError(
                f"The distribution of {name!r}, a "
                f"{type(distribution).__name__}, cannot be saved: give it "
                "as one of surpyval's, Beta.from_params([2, 18]) for "
                "example."
            )
    return {"parameters": {n: serialise_model(d) for n, d in spec.items()}}


def _uncertainty_from_list(entries, groups) -> dict:
    """The uncertainty ``_uncertainty_to_list`` saved, over the loaded
    common-cause ``groups``."""
    out: dict = {}
    for entry in entries or ():
        if "ccf_models" in entry:
            saved = _ccf_from_list(entry["ccf_models"])
            spec: Any = [group.model for group in saved]
        else:
            spec = _drawn_from_dict(entry)
        if "ccf_group" in entry:
            out[groups[entry["ccf_group"]]] = spec
            continue
        names = tuple(_node_name(name) for name in entry["events"])
        out[names[0] if len(names) == 1 else names] = spec
    return out


def _drawn_from_dict(d: dict) -> Any:
    """What ``_drawn_to_dict`` saved."""
    if "fit" in d:
        return "fit"
    if "models" in d:
        return [deserialise_model(m) for m in d["models"]]
    if "roles" in d:
        return {role: _drawn_from_dict(s) for role, s in d["roles"].items()}
    return {n: deserialise_model(m) for n, m in d["parameters"].items()}


def _ccf_from_list(ccf_list):
    from repyability.rbd.ccf import (
        MGL,
        AlphaFactor,
        BetaFactor,
        CCFGroup,
        Shocks,
    )

    if not ccf_list:
        return None
    groups = []
    for entry in ccf_list:
        model_dict = entry["model"]
        kind = model_dict["kind"]
        basis = model_dict.get("basis", "probability")
        # A file saved by 0.23 or before names how the shared causes of a
        # probability split combine only where they are independent:
        # exclusive was the default then, and stays what the file means.
        shocks = model_dict.get(
            "shocks", "exclusive" if basis == "probability" else None
        )
        if kind == "shocks":
            model: object = Shocks(
                model_dict["rate"],
                model_dict["p"],
                model_dict["lethal_rate"],
            )
        elif kind == "beta_factor":
            model = BetaFactor(model_dict["beta"], basis=basis)
        elif kind == "mgl":
            model = MGL(
                *model_dict["letters"],
                basis=basis,
                shocks=shocks,
            )
        elif kind == "alpha_factor":
            model = AlphaFactor(
                model_dict["alphas"],
                testing=model_dict["testing"],
                basis=basis,
                shocks=shocks,
            )
        else:
            raise ValueError(f"Unknown CCF model kind {kind!r}.")
        members = [_node_name(m) for m in entry["members"]]
        groups.append(CCFGroup(members, model))
    return groups


def _dependencies_to_list(dependencies) -> list:
    from repyability.rbd.dependencies import Cascade

    return [
        {
            "triggers": list(dependency.triggers),
            "dependents": list(dependency.dependents),
            **(
                {"factor": dependency.factor}
                if isinstance(dependency, Cascade)
                else {"effect": dependency.effect}
            ),
            "k": dependency.k,
        }
        for dependency in dependencies
    ]


def _dependencies_from_list(saved) -> list:
    from repyability.rbd.dependencies import Cascade, FunctionalDependency

    return [
        (Cascade if "factor" in entry else FunctionalDependency)(
            [_node_name(name) for name in entry["triggers"]],
            [_node_name(name) for name in entry["dependents"]],
            entry["factor"] if "factor" in entry else entry["effect"],
            entry["k"],
        )
        for entry in saved
    ]


#: What the ``"type"`` of a diagram with dependencies ends with: a release
#: that knows of none refuses the type, where it would otherwise read the
#: diagram and leave its dependencies out.
_WITH_DEPENDENCIES = " with dependencies"


def saved_class(d: Mapping) -> Optional[str]:
    """The name of the class of the diagram saved as ``d``, or None if it
    names none."""
    kind = d.get("type")
    if isinstance(kind, str):
        return kind.removesuffix(_WITH_DEPENDENCIES)
    return kind


def rbd_to_dict(rbd: RBD) -> dict:
    """Serialise an RBD (NonRepairableRBD or RepairableRBD) to a dict."""
    # As given: a diagram with shock groups or dependencies keeps them,
    # not what it wrote into its structure for them.
    args = getattr(rbd, "_given_args", rbd._init_args)
    out = {
        "repyability_version": __version__,
        "type": type(rbd).__name__,
        "edges": [list(e) for e in args["edges"]],
        "k": _k_to_list(args["k"]),
        "capacity": _capacity_to_list(args.get("capacity")),
        "input_node": args["input_node"],
        "output_node": args["output_node"],
        "on_infeasible_rbd": args["on_infeasible_rbd"],
    }
    if getattr(rbd, "unit", None) is not None:
        # The models' unit, for a reader (the models keep their own
        # labels; loading works it out from them again).
        out["unit"] = rbd.unit
    if out["type"] == "RepairableRBD":
        out["components"] = [
            {"node": n, "component": _serialise_component(v)}
            for n, v in args["components"].items()
        ]
        out["downtime_cost_rate"] = args.get("downtime_cost_rate", 0.0)
        if args.get("repair_crews") is not None:
            out["repair_crews"] = _crews_to_saved(rbd)
        if getattr(rbd, "crew_cost_rate", 0.0):
            out["crew_cost_rate"] = rbd.crew_cost_rate
        if getattr(rbd, "call_out", None) is not None:
            out["call_out"] = {
                key: _time_to_saved(value) if key == "delay" else value
                for key, value in rbd.call_out.items()
            }
        if args.get("maintenance_groups"):
            # Each group's options, by name (a name may not be a JSON key).
            out["maintenance_groups"] = [
                {"group": name, **_group_options(options)}
                for name, options in args["maintenance_groups"].items()
            ]
        if args.get("ccf_groups"):
            out["ccf_groups"] = _ccf_to_list(args["ccf_groups"])
        if args.get("shutdowns"):
            # Each shutdown's spec, by name (a name may not be a JSON key).
            out["shutdowns"] = [
                {"shutdown": name, **_shutdown_spec(spec)}
                for name, spec in args["shutdowns"].items()
            ]
    else:
        nodes = set(args["reliabilities"].keys())
        out["reliabilities"] = [
            {
                "node": n,
                "model": _serialise_reliability_value(n, v, nodes),
            }
            for n, v in args["reliabilities"].items()
        ]
        out["ccf_groups"] = _ccf_to_list(args.get("ccf_groups"))
    if args.get("dependencies"):
        out["type"] += _WITH_DEPENDENCIES
        out["dependencies"] = _dependencies_to_list(args["dependencies"])
    return out


def _time_to_saved(time):
    """A crew's delay as plain data: a fixed time, or its model."""
    return time if isinstance(time, float) else serialise_model(time)


def _time_from_saved(saved):
    """What ``_time_to_saved`` saved."""
    return deserialise_model(saved) if isinstance(saved, dict) else saved


def _crews_to_saved(rbd):
    """A diagram's repair crews as plain data: how many, or with a delay
    or working hours a dict of the number and those. (A release before
    them refuses such a dict, where a key of their own it would pass
    over, and work the diagram out without them.)"""
    crews = int(rbd.repair_crews)
    if rbd.crew_delay is None and rbd.crew_hours is None:
        return crews
    out: dict = {"crews": crews}
    if rbd.crew_delay is not None:
        out["delay"] = {
            **rbd.crew_delay,
            "time": _time_to_saved(rbd.crew_delay["time"]),
        }
    if rbd.crew_hours is not None:
        out["hours"] = {
            **rbd.crew_hours,
            "on": [list(shift) for shift in rbd.crew_hours["on"]],
        }
    return out


def _crews_from_saved(saved, call_out) -> dict:
    """The constructor's arguments for the repair crews saved by
    ``_crews_to_saved``, and for the ``call_out`` saved beside them."""
    out: dict = {"repair_crews": saved, "call_out": call_out}
    if isinstance(saved, dict):
        out["repair_crews"] = saved["crews"]
        out["crew_hours"] = saved.get("hours")
        delay = saved.get("delay")
        if delay is not None:
            delay = {**delay, "time": _time_from_saved(delay["time"])}
        out["crew_delay"] = delay
    if call_out is not None and "delay" in call_out:
        out["call_out"] = {
            **call_out,
            "delay": _time_from_saved(call_out["delay"]),
        }
    return out


def _shutdown_spec(spec: dict) -> dict:
    """A shutdown's spec as plain data: its numbers as floats, its times
    as a list, its scope's nodes as they are."""
    out: dict = {}
    for key, value in spec.items():
        if key == "times":
            out[key] = [float(t) for t in np.atleast_1d(value)]
        elif key == "scope":
            out[key] = None if value is None else list(value)
        elif key == "idle_ageing":
            out[key] = bool(value)
        elif key == "opportunistic" and isinstance(value, dict):
            # By component, as pairs (a name may not be a JSON key).
            out[key] = [[node, float(age)] for node, age in value.items()]
        elif value is not None:
            out[key] = float(value)
    return out


def rbd_from_dict(d: dict) -> RBD:
    """Reconstruct an RBD from :func:`rbd_to_dict`'s output."""
    # Lazy imports to avoid an import cycle (these modules import this one).
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD
    from repyability.rbd.repairable_rbd import RepairableRBD

    rbd_type = saved_class(d)
    edges = [tuple(_node_name(n) for n in e) for e in d["edges"]]
    common = dict(
        k=_k_from_list(d.get("k")),
        capacity=_capacity_from_list(d.get("capacity")),
        input_node=_node_name(d.get("input_node")),
        output_node=_node_name(d.get("output_node")),
        on_infeasible_rbd=d.get("on_infeasible_rbd", "raise"),
        dependencies=_dependencies_from_list(d.get("dependencies") or ()),
    )
    if rbd_type == "RepairableRBD":
        components = {
            _node_name(e["node"]): _deserialise_component(e["component"])
            for e in d["components"]
        }
        groups = {
            _node_name(e["group"]): {
                key: value for key, value in e.items() if key != "group"
            }
            for e in d.get("maintenance_groups") or ()
        }
        shutdowns = {
            _node_name(e["shutdown"]): {
                key: (
                    [_node_name(n) for n in value]
                    if key == "scope" and value is not None
                    else (
                        {_node_name(n): age for n, age in value}
                        if key == "opportunistic" and isinstance(value, list)
                        else value
                    )
                )
                for key, value in e.items()
                if key != "shutdown"
            }
            for e in d.get("shutdowns") or ()
        }
        return RepairableRBD(
            edges,
            components,
            downtime_cost_rate=d.get("downtime_cost_rate", 0.0),
            crew_cost_rate=d.get("crew_cost_rate", 0.0),
            **_crews_from_saved(d.get("repair_crews"), d.get("call_out")),
            maintenance_groups=groups or None,
            ccf_groups=_ccf_from_list(d.get("ccf_groups")),
            shutdowns=shutdowns or None,
            **common,
        )
    if rbd_type == "NonRepairableRBD":
        reliabilities = {
            _node_name(e["node"]): _deserialise_reliability_value(e["model"])
            for e in d["reliabilities"]
        }
        return NonRepairableRBD(
            edges,
            reliabilities,
            ccf_groups=_ccf_from_list(d.get("ccf_groups")),
            **common,
        )
    raise ValueError(f"Unknown RBD type {rbd_type!r}.")


def rbd_to_json(rbd: RBD, **json_kwargs) -> str:
    """Serialise an RBD to a JSON string (kwargs pass to ``json.dumps``)."""
    return json.dumps(rbd_to_dict(rbd), **json_kwargs)


def rbd_from_json(s: str) -> RBD:
    """Reconstruct an RBD from a JSON string."""
    return rbd_from_dict(json.loads(s))


def _demand_plan_dict(plan) -> dict:
    """A demand plan (a dict of ``"times"`` and ``"rates"``, or a
    ``DutySchedule`` of its rates) as JSON, a dict of them."""
    if isinstance(plan, dict):
        unit, times, rates = (
            plan.get("unit", "hours"),
            plan["times"],
            plan["rates"],
        )
    else:
        unit, times, rates = plan.unit, plan.times, plan.shares
    return {
        "unit": str(unit),
        "times": [float(t) for t in np.ravel(times)],
        "rates": [float(r) for r in np.ravel(rates)],
    }


def _duty_plan_dict(plan) -> dict:
    """A duty plan that changes over time (a ``DutySchedule``, or its
    dict) as JSON."""
    if isinstance(plan, dict):
        unit, times, shares, use = (
            plan.get("unit", "hours"),
            plan["times"],
            plan["shares"],
            plan.get("use"),
        )
    else:
        unit, times, shares = plan.unit, plan.times, plan.shares
        use = getattr(plan, "use", None)
    out = {
        "unit": str(unit),
        "times": [float(t) for t in times],
        "shares": [float(x) for x in shares],
    }
    if use is not None:
        # Rates of a unit of use (km per hour), not shares of the time.
        out["use"] = str(use)
    return out
