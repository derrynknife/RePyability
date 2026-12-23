"""Parameter uncertainty in an event tree (``event_tree.py``): the spread
of each sequence's and each outcome's frequency over plausible models of
the events and plausible frequencies of the initiating event.

An event is drawn as the analyses of its own kind draw it: the model of one
that is not repaired as a network's element's is (``rbd.uncertainty``), and
a repaired one's life, repair and tests as a diagram's component's are
(``rbd._repairable_uncertainty``). It is drawn once for the whole tree, so
a draw gives an event one model in every heading that has it. Each draw is
then worked out as the tree itself is: the events' probabilities are a
fault tree's, and each sequence's its own tree's.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any, Dict, Hashable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.fault_tree import FaultTree
from repyability.rbd import _repairable_uncertainty
from repyability.rbd._model_utils import is_fixed_probability
from repyability.rbd.results import UncertaintyResult
from repyability.rbd.uncertainty import (
    GIVEN,
    _quantiles,
    band,
    carried,
    check_draws,
    checked_sources,
    draw_models,
    draw_with,
    fitted_together,
    input_band,
)


class _Inputs(NamedTuple):
    """An event tree's uncertain inputs, checked: the events that are not
    repaired, each (or each tuple of them that share their draws) with its
    uncertainty; the repaired events'; and the distribution of the
    initiating event's frequency, None where it is certain."""

    events: List[Tuple[tuple, Any]]
    repaired: List[_repairable_uncertainty.Source]
    frequency: Any


def _label(members: tuple) -> str:
    return (
        f"Event {members[0]!r}"
        if len(members) == 1
        else f"Events {list(members)!r}"
    )


def _fitted(tree, models: Dict[Hashable, Any]) -> dict:
    """The uncertainty drawn when none is given: ``"fit"`` for every model
    of an event that is a fit, a repaired event's by its role."""
    out: dict = dict(
        fitted_together(
            {e: m for e, m in models.items() if not isinstance(m, dict)}
        )
    )
    if tree._pool.is_repairable:
        out.update(_repairable_uncertainty.fitted(tree._pool._repaired))
    if not out:
        raise ValueError(
            "No event's model is a surpyval fit with a parameter "
            "covariance, or a Bayesian fit, which the uncertainty is drawn "
            "from by default: give the uncertain events, uncertainty="
            "{event: {'p': distribution}} for one given as a probability, "
            "say, and {None: {'frequency': distribution}} for the "
            "initiating event."
        )
    return out


def _frequency(tree, spec) -> Any:
    """The distribution of the initiating event's frequency, checked."""
    if isinstance(tree.initiator, FaultTree):
        raise NotImplementedError(
            "The initiating event (None) is a fault tree, whose long-run "
            "frequency is not drawn here: give the event tree that "
            "frequency as a number (initiator.system_failure_frequency()) "
            "to give it a distribution."
        )
    if not (isinstance(spec, Mapping) and set(spec) == {"frequency"}):
        raise ValueError(
            "The initiating event (None) has one parameter, its "
            "'frequency': give its uncertainty as {None: {'frequency': "
            f"distribution}}}}, got {spec!r}."
        )
    return spec["frequency"]


def _inputs(tree, uncertainty) -> _Inputs:
    """The uncertain inputs (see ``EventTree.outcome_frequencies_
    uncertainty``), checked; by default, every fitted event."""
    models = {event: tree._event_model(event) for event in tree.events}
    if uncertainty is None:
        uncertainty = _fitted(tree, models)
    if not (isinstance(uncertainty, Mapping) and uncertainty):
        raise ValueError(
            "Give the uncertain events: uncertainty={event: {'p': "
            "distribution}}, for example, and {None: {'frequency': "
            "distribution}} for the initiating event; got "
            f"{uncertainty!r}."
        )
    events: Dict[Hashable, Any] = {}
    repaired: Dict[Hashable, Any] = {}
    frequency = None
    for key, spec in uncertainty.items():
        members = (
            (key,) if key in models or not isinstance(key, tuple) else key
        )
        if key is None:
            frequency = _frequency(tree, spec)
        elif members and all(
            isinstance(models.get(event), dict) for event in members
        ):
            repaired[key] = spec
        else:
            events[key] = spec
    return _Inputs(
        checked_sources(
            models, events, _label, "an event of the event tree's headings"
        ),
        (
            _repairable_uncertainty.sources(tree._pool._repaired, repaired)[0]
            if repaired
            else []
        ),
        frequency,
    )


def _draw(
    tree, inputs: _Inputs, n: int, source
) -> Tuple[Dict[Hashable, list], Optional[np.ndarray]]:
    """``n`` plausible models of each uncertain event (a repaired one's
    specs), and ``n`` plausible frequencies of the initiating event (None
    where it is certain): last, so that the events' draws are the same
    whether or not it is."""
    drawn: Dict[Hashable, list] = {}
    for members, spec in inputs.events:
        first = tree._event_model(members[0])
        models = draw_models(first, spec, n, source, _label(members))
        for event in members:
            drawn[event] = carried(models, first, tree._event_model(event))
    if inputs.repaired:
        diagram = tree._pool._repaired
        roles = _repairable_uncertainty.drawn_inputs(
            diagram, inputs.repaired, n, source
        )
        specs = [
            _repairable_uncertainty.respecified(
                diagram, inputs.repaired, roles, i
            )
            for i in range(n)
        ]
        drawn.update({e: [spec[e] for spec in specs] for e in specs[0]})
    if inputs.frequency is None:
        return drawn, None
    values = _quantiles(
        inputs.frequency, n, source, "The initiating event", "frequency"
    )
    if not (np.isfinite(values).all() and (values >= 0.0).all()):
        raise ValueError(
            "The initiating event: the distribution for 'frequency' gives "
            "values that are not finite frequencies, 0 or more."
        )
    return drawn, values


def _band(tree, inputs: _Inputs) -> str:
    """What the band over draws of ``inputs`` is (``uncertainty.band``)."""
    kinds = [
        input_band(tree._event_model(members[0]), spec)
        for members, spec in inputs.events
    ]
    if inputs.repaired:
        kinds.append(
            _repairable_uncertainty.band_of(
                tree._pool._repaired, inputs.repaired, {}
            )
        )
    if inputs.frequency is not None:
        kinds.append(GIVEN)
    return band(kinds)


def _samples(
    tree, t, uncertainty, n_draws, seed, sampling
) -> Tuple[Dict[tuple, np.ndarray], str]:
    """Each sequence's frequency in every draw, a row a draw in the shape
    of ``t``, and what the band over the draws is."""
    n = check_draws(n_draws)
    inputs = _inputs(tree, uncertainty)
    times, shape = tree._pool._times(t)
    drawn, rates = draw_with(
        lambda count, source: _draw(tree, inputs, count, source),
        n,
        seed,
        sampling,
    )
    if t is None and not all(
        is_fixed_probability(m) for models in drawn.values() for m in models
    ):
        raise ValueError(
            "t is required: a model drawn for an event gives a probability "
            "that depends on time."
        )
    # Each event's probabilities in every draw, a draw's times together:
    # those of an event left as it is, repeated.
    size = n * len(times)
    p, q = (
        {event: np.tile(row, n) for event, row in rows.items()}
        for rows in tree._pool._event_probabilities(times)
    )
    for event, models in drawn.items():
        rows = [tree._alone(event, model, times) for model in models]
        p[event] = np.concatenate([row[0] for row in rows])
        q[event] = np.concatenate([row[1] for row in rows])
    rate = np.repeat(
        np.full(n, tree.frequency) if rates is None else rates, len(times)
    )
    out = {}
    for path in tree.sequences:
        sequence = tree._sequence_tree(path, None)
        value = (
            np.ones(size)
            if sequence is None
            else sequence._independent_top(p, q, size)
        )
        out[path] = (rate * value).reshape((n,) + shape)
    return out, _band(tree, inputs)


def _spread(nominal, samples: Mapping, kind: str) -> Any:
    """``nominal``, a result of the tree's own models, with each of its
    frequencies as the spread of its ``samples``."""
    return dataclasses.replace(
        nominal,
        frequencies={
            key: UncertaintyResult(
                samples=values,
                nominal=nominal.frequencies[key],
                n_draws=len(values),
                band=kind,
            )
            for key, values in samples.items()
        },
    )


def sequence_frequencies(tree, t, uncertainty, n_draws, seed, sampling):
    """See ``EventTree.sequence_frequencies_uncertainty``."""
    samples, kind = _samples(tree, t, uncertainty, n_draws, seed, sampling)
    return _spread(tree.sequence_frequencies(t), samples, kind)


def outcome_frequencies(tree, t, uncertainty, n_draws, seed, sampling):
    """See ``EventTree.outcome_frequencies_uncertainty``."""
    samples, kind = _samples(tree, t, uncertainty, n_draws, seed, sampling)
    nominal = tree.outcome_frequencies(t)
    return _spread(
        nominal,
        {
            outcome: np.sum([samples[path] for path in paths], axis=0)
            for outcome, paths in nominal.sequences.items()
        },
        kind,
    )
