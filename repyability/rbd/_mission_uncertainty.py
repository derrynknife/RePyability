"""How sure a phased mission's or a campaign's values are, from what is known
of its lives (UC-151 of the maintenance README): the range of each value over
plausible models of the blocks, and, for a mission, each uncertain input's
share of it.

The models are drawn as a repairable diagram's are, by the same functions
(``_repairable_uncertainty``): a fit from its parameter covariance or its
posterior, once a draw for all the blocks that hold it, or a model from the
distributions or the list given. ``Models`` is what those functions read: each
block's life, its repair where it is repaired during the phases, and, under
``(block, phase)``, the model a phase gives a block of its own
(``BlockSetting``'s ``model``).

Each draw is the mission (or the campaign) with the models drawn, its value
worked out exactly as the mission's own is. Only the parameters are drawn: a
value that would be simulated is refused, as a range over draws would hold the
simulation's error too.
"""

import copy
import dataclasses
from collections.abc import Mapping
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterator,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd import _repairable_uncertainty as drawn
from repyability.rbd import _units
from repyability.rbd._mission_chain import ChainRefused
from repyability.rbd.results import UncertaintyImportance, UncertaintyResult
from repyability.rbd.routes import Refused
from repyability.utils.checks import is_number, one_of

#: The quantities whose variance ``PhasedMission.uncertainty_importance``
#: shares out, by the name of their method less ``_uncertainty``.
QUANTITIES = ("sf", "bx_life", "mean_time_to_failure", "expected_mission_time")


class Models:
    """The models of a mission, a campaign or a network, as
    ``_repairable_uncertainty`` reads a diagram's: each component's spec by
    role (its ``"reliability"``, and its ``"repairability"`` if it has
    one), and the common-cause groups. ``in_phases`` names the components
    that are a phase's own model of a block, and ``given_lives`` holds the
    lives as given of those held as the life and repair a fitted process
    is (``RepairableRBD._given_lives``)."""

    def __init__(
        self,
        components: Dict[Hashable, Dict[str, Any]],
        ccf_groups: Sequence[Any] = (),
        in_phases: Sequence[Hashable] = (),
        given_lives: Optional[Mapping] = None,
    ):
        self.components = components
        self.ccf_groups = list(ccf_groups)
        self.in_phases = list(in_phases)
        self._given_lives = dict(given_lives or {})
        self._init_args = {"components": components}

    def draws(
        self, uncertainty, n_draws: int, seed, sampling: str
    ) -> Tuple[Iterator[Dict[str, Any]], str]:
        """What each of ``n_draws`` draws changes
        (``_repairable_uncertainty.changes``), one after another, and what
        the band over them is."""
        inputs, groups = drawn.sources(self, uncertainty)
        found = drawn.draws(self, inputs, groups, n_draws, seed, sampling)
        return (
            (drawn.changes(self, inputs, *found, i) for i in range(n_draws)),
            drawn.band_of(self, inputs, groups),
        )


def of_campaign(campaign) -> Models:
    """The lives of a ``Campaign``'s components, which every member and leg
    shares (see ``Models``)."""
    return Models(
        {node: {"reliability": m} for node, m in campaign.components.items()}
    )


def route_notes(models: Models) -> Tuple[str, str]:
    """What ``analysis_routes`` adds on the models held
    (``_repairable_uncertainty.route_notes``): to a range's route, and to
    that of the delta method's shares."""
    ranged, varied = drawn.route_notes(models)
    if models.in_phases:
        varied += (
            " The delta method refuses the models phases give blocks of "
            f"their own ({', '.join(map(repr, models.in_phases))}), which "
            "are not levers of parameter_sensitivity: method='sobol' takes "
            "them."
        )
    return ranged, varied


# ----------------------------------------------------------------------
# A mission
# ----------------------------------------------------------------------


def of_mission(mission) -> Models:
    """The models a ``PhasedMission`` was given (see ``Models``); refused
    where its values are simulated: with blocks on standby or repaired,
    and no Markov chain to work them out."""
    try:
        mission._require_exact()
    except ChainRefused as error:
        raise NotImplementedError(
            "The ranges over the lives' uncertainty of a mission with "
            f"{mission._chained()} are worked out from each draw's Markov "
            f"chain, as its reliability is: {error.reason}. Otherwise draw "
            "the lives yourself and simulate a mission of each "
            "(method='simulate') to see how far its values move."
        ) from error
    components: Dict[Hashable, Dict[str, Any]] = {
        node: {"reliability": model} for node, model in mission._given.items()
    }
    for node, repair in mission.repairability.items():
        components[node]["repairability"] = repair
    args, in_phases = mission._init_args, []
    for phase in args["phases"] if "rbd" in args else ():
        for node, setting in phase.blocks.items():
            if setting.model is None or node not in mission._given:
                continue
            name = (node, phase.name)
            if name in components:
                raise Refused(
                    f"The uncertainty of block {node!r}, of its model in "
                    f"phase {phase.name!r}, is given under {name!r}, which "
                    "names another block of the mission: rename that block."
                )
            components[name] = {"reliability": setting.model}
            in_phases.append(name)
    return Models(components, mission.ccf_groups, in_phases)


def with_models(mission, changed: Dict[str, Any]):
    """The mission with a draw's models (``Models.draws``)."""
    return mission._rebuilt(
        mission._args_with(changed["components"], changed.get("ccf_groups"))
    )


def _quantity(mission, of: str, x) -> Callable[[Any], Any]:
    """The quantity ``of`` at ``x``, worked out exactly, as a function of a
    mission: a number, or an array for an array ``x``; ``inf`` for a B-life
    a draw's missions never reach, and ``nan`` for the mean time to failure
    of a draw that cannot fail. What the mission itself has no value of is
    refused here, as its own method refuses it."""
    if of == "sf":
        if x is None:
            return lambda m: m._exact(len(m.phases))[0]
        times = mission._times(x, "x")
        return lambda m: m._exact_over_time(times)
    if of == "bx_life":
        mission.bx_life(x)
        targets = 1.0 - np.asarray(x, dtype=float) / 100.0
        return lambda m: m._first_below(targets)
    if of == "mean_time_to_failure":
        mission.mean_time_to_failure()
        return lambda m: m._mean_failure()
    if of == "expected_mission_time":
        return lambda m: m.expected_mission_time("exact")
    return lambda m: np.array(m._phase_failures())


def mission_range(
    mission,
    of: str,
    x,
    uncertainty: Optional[Dict[Hashable, Any]],
    n_draws: int,
    seed,
    sampling: str,
) -> UncertaintyResult:
    """The range of the quantity ``of`` (a method of the mission's, by
    name) at ``x`` over draws of its uncertain models."""
    models = of_mission(mission)
    value = _quantity(mission, of, x)
    # The mission's own value first: what it refuses, every draw would.
    nominal = value(mission)
    changes, band = models.draws(uncertainty, n_draws, seed, sampling)
    samples = [value(with_models(mission, changed)) for changed in changes]
    return _units.stamp_unit(
        UncertaintyResult(
            np.array(samples),
            nominal if np.ndim(nominal) else float(nominal),
            n_draws,
            band,
        ),
        mission.unit,
    )


def uncertainty_importance(
    mission,
    x,
    uncertainty: Optional[Dict[Hashable, Any]],
    *,
    of: str,
    method: str,
    n_draws: int,
    seed,
    sampling: str,
    rel_step: float,
) -> UncertaintyImportance:
    """See ``PhasedMission.uncertainty_importance``."""
    one_of("of", of, QUANTITIES)
    if of == "bx_life" and (x is None or np.ndim(x) != 0):
        raise ValueError("of='bx_life' needs a number x: the percentage.")
    if of not in ("sf", "bx_life") and x is not None:
        raise ValueError(f"x is not taken for of={of!r}.")
    if not (is_number(rel_step) and 0.0 < float(rel_step) < 1.0):
        raise ValueError(
            f"rel_step must be a number between 0 and 1, got {rel_step!r}."
        )
    models = of_mission(mission)
    value = _varied(mission, of, x)

    def moved(m) -> np.ndarray:
        """The quantity of a mission with a lever moved, refused where it
        has none, so that the difference is taken on the other side."""
        found = value(m)
        if not np.isfinite(found).all():
            raise ValueError(f"The mission has no {of}.")
        return found

    def parts(inputs, groups) -> list:
        """Each input's part of the variance, by the delta method."""
        return drawn.delta(
            models,
            of,
            x,
            None,
            inputs,
            groups,
            rel_step,
            derivatives=drawn.LeverDerivatives(mission, moved, rel_step),
            lever=_lever,
        )

    def rows(inputs, by_input, by_group) -> np.ndarray:
        """The quantity of each draw."""
        found = np.array(
            [
                value(
                    with_models(
                        mission,
                        drawn.changes(models, inputs, by_input, by_group, i),
                    )
                )
                for i in range(n_draws)
            ]
        )
        without = np.count_nonzero(~np.isfinite(found).all(axis=1))
        if without:
            raise ValueError(
                f"In {without} of {n_draws} draws the mission has no {of} "
                "(too few missions fail), so its variance has no value to "
                "share out: take of='sf', the reliability's, or "
                "method='delta', about the blocks' own models."
            )
        return found

    return _units.stamp_unit(
        drawn.importance(
            models,
            x,
            uncertainty,
            method,
            parts=parts,
            quantity=rows,
            n_draws=n_draws,
            seed=seed,
            sampling=sampling,
        ),
        mission.unit,
    )


def _lever(role: str, name: str) -> str:
    """What the lever of the parameter ``name`` of a block's model in
    ``role`` is called (``_sensitivity._mission_levers``)."""
    return name if role == "reliability" else f"{role}.{name}"


def _varied(mission, of: str, x) -> Callable[[Any], np.ndarray]:
    """``_quantity``, flat, for its variance: where the mission's
    reliability is more than a half, less its unreliability, which varies
    as much and keeps its digits."""
    value = _quantity(mission, of, x)
    if of != "sf":
        return lambda m: np.ravel(value(m))

    def sides(m) -> Tuple[np.ndarray, np.ndarray]:
        works, fails = (
            m._exact(len(m.phases))
            if x is None
            else m._over_time(m._times(x, "x"))
        )
        return np.ravel(works), np.ravel(fails)

    works, fails = sides(mission)

    def smaller(m) -> np.ndarray:
        up, down = sides(m)
        return np.where(fails < works, -down, up)

    return smaller


# ----------------------------------------------------------------------
# A campaign
# ----------------------------------------------------------------------

#: What the refusal of a campaign's ranges points to, where its values are
#: not worked out exactly.
SIMULATE_DRAWS = (
    "The ranges over the lives' uncertainty are worked out exactly for each "
    "draw: otherwise draw the lives yourself and simulate a campaign of each "
    '(method="simulate") to see how far its values move.'
)


def campaign_range(
    campaign,
    analysis: Callable[[Any], Any],
    fields: Sequence[str],
    uncertainty: Optional[Dict[Hashable, Any]],
    n_draws: int,
    seed,
    sampling: str,
):
    """The result of ``analysis(campaign)``, with the ranges of its
    ``fields`` over draws of the components' uncertain lives as its
    ``uncertainty``: each field laid out as its values are, an
    ``UncertaintyResult`` in place of each array."""
    # The campaign's own values first: what they refuse, every draw would.
    results = [analysis(campaign)]
    changes, band = of_campaign(campaign).draws(
        uncertainty, n_draws, seed, sampling
    )
    for changed in changes:
        # A campaign's exact values take its lives from ``components``
        # alone.
        made = copy.copy(campaign)
        made.components = {
            **campaign.components,
            **{n: s["reliability"] for n, s in changed["components"].items()},
        }
        results.append(analysis(made))

    def laid_out(values: list) -> Any:
        nominal, *samples = values
        if isinstance(nominal, Mapping):
            return {k: laid_out([v[k] for v in values]) for k in nominal}
        return _units.stamp_unit(
            UncertaintyResult(np.array(samples), nominal, n_draws, band),
            campaign.unit,
        )

    ranges = {f: laid_out([getattr(r, f) for r in results]) for f in fields}
    return _units.stamp_unit(
        dataclasses.replace(results[0], uncertainty=ranges), campaign.unit
    )
