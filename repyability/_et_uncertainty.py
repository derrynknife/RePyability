"""Parameter uncertainty in an event tree (``event_tree.py``): what the tree
and its headings' trees carry of it, as one, and the spread of each
sequence's and each outcome's frequency over plausible models of the events
and plausible frequencies of the initiating event.

An event is drawn as the analyses of its own kind draw it: the model of one
that is not repaired as a diagram's node's is (``rbd.uncertainty``), and a
repaired one's life, repair and tests as a diagram's component's are
(``rbd._repairable_uncertainty``). It is drawn once for the whole tree, so
a draw gives an event one model in every heading that has it. An initiating
event that is a fault tree is drawn through that tree's events. Each draw
is then worked out as the tree itself is: the events' probabilities are a
fault tree's, and each sequence's its own tree's.
"""

import dataclasses
import functools
from collections.abc import Mapping
from typing import Any, Dict, Hashable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.event_tree import _same
from repyability.fault_tree import FaultTree
from repyability.rbd import _repairable_uncertainty
from repyability.rbd._model_utils import is_fixed_probability
from repyability.rbd._sensitivity import _outcomes
from repyability.rbd.results import UncertaintyResult
from repyability.rbd.uncertainty import (
    GIVEN,
    _quantiles,
    _quantiles_at,
    band,
    carried,
    check_draws,
    draw_models,
    draw_with,
    fitted_together,
    input_band,
    input_label,
    warn_half_named,
    warn_if_few,
    with_fits,
)

_label = functools.partial(input_label, "event")

# -- what the tree carries ---------------------------------------------------


def taken(tree, uncertainty) -> Dict[Hashable, Any]:
    """The ``uncertainty`` an event ``tree`` is given, checked as the
    methods that draw it check theirs. With what the headings' trees carry
    for the other events, it is what ``tree._pool`` then carries."""
    pool = tree._pool
    events = uncertainty
    if isinstance(uncertainty, Mapping) and None in uncertainty:
        spread = _frequency(tree, uncertainty[None])
        _drawn_frequencies(spread, 0, np.random.default_rng(0))
        events = {k: spec for k, spec in uncertainty.items() if k is not None}
    pool.uncertainty = pool._validated_uncertainty(events)
    pool.uncertainty = _joined(tree)
    return dict(uncertainty or {})


def _frequency(tree, spec) -> Any:
    """The distribution of the initiating event's frequency, checked."""
    if not tree._has_own_frequency:
        raise NotImplementedError(
            "The initiating event (None) is a fault tree, which is drawn "
            "through its own events, by default: give that tree their "
            "uncertainty (FaultTree(..., uncertainty=)), or give the event "
            "tree its frequency as a number "
            "(initiator.system_failure_frequency()), which takes a "
            "distribution."
        )
    if not (isinstance(spec, Mapping) and set(spec) == {"frequency"}):
        raise ValueError(
            "The initiating event (None) has one parameter, its "
            "'frequency': give its uncertainty as {None: {'frequency': "
            f"distribution}}}}, got {spec!r}."
        )
    return spec["frequency"]


#: An event's uncertain model: the event, and the model's role in it (a
#: life or a probability is the ``"reliability"``).
_Model = Tuple[Hashable, str]


def _joined(tree) -> Dict[Hashable, Any]:
    """What an event ``tree`` was given (its ``_pool``'s) and, for the other
    events, what its headings' trees carry, as one: an event of several
    headings is drawn once for them all, with every event that one of them
    draws it together with. Refused where two of them disagree."""
    given = _by_model(tree._pool)
    settled = {event for models, _ in given for event, _ in models}
    carried = [
        (heading, [m for m in models if m[0] not in settled], spec)
        for heading, model in tree.headings.items()
        if isinstance(model, FaultTree)
        for models, spec in _by_model(model)
    ]
    said: Dict[_Model, Tuple[Hashable, Any]] = {}  # by which heading: what
    together: Dict[_Model, Dict[_Model, None]] = {}  # each with the others
    for heading, models, spec in carried:
        joined: Dict[_Model, None] = {}
        for model in models:
            first, theirs = said.setdefault(model, (heading, spec))
            if not _alike(theirs, spec):
                raise ValueError(
                    f"Headings {first!r} and {heading!r} give "
                    f"{_named(tree, model)} different uncertainties: {_ONE}"
                )
            joined.update(together.get(model, {model: None}))
        together.update(dict.fromkeys(joined, joined))
    apart: Dict[Tuple[Hashable, int], _Model] = {}
    for heading, models, _ in carried:
        for model in models[:1]:
            other = apart.setdefault((heading, id(together[model])), model)
            if other != model:
                raise ValueError(
                    f"Heading {heading!r} draws {_named(tree, other)} and "
                    f"{_named(tree, model)} apart, and another heading draws "
                    f"them together: {_ONE}"
                )
    draws = {
        id(t): (list(t), said[next(iter(t))][1]) for t in together.values()
    }
    out: Dict[Hashable, Any] = {}
    for models, spec in [*given, *draws.values()]:
        names = tuple(event for event, _ in models)
        key = names if len(names) > 1 else names[0]
        event, role = models[0]
        if isinstance(tree.events[event], dict):
            out.setdefault(key, {})[role] = spec
        else:
            out[key] = spec
    return out


#: What to do where the headings disagree on an event's uncertainty.
_ONE = (
    "an event is drawn once, for every heading that has it. Give it one "
    "uncertainty in their trees, or give the event tree its uncertainty "
    "(uncertainty=), which stands in place of theirs."
)


def _named(tree, model: _Model) -> str:
    """An uncertain model in words, for a message."""
    event, role = model
    if isinstance(tree.events[event], dict):
        return f"the {role} of event {event!r}"
    return f"event {event!r}"


def _by_model(tree: FaultTree) -> List[Tuple[List[_Model], Any]]:
    """What a fault ``tree`` carries the uncertainty of: the models drawn
    together, and what they are drawn from."""
    inputs, _ = tree._uncertain_inputs()
    return [
        ([(event, role) for event in members], spec)
        for members, specs in inputs
        for role, spec in specs.items()
    ]


#: The probabilities at which two distributions are compared.
_AT = np.linspace(0.05, 0.95, 19)


def _alike(a, b) -> bool:
    """Whether two uncertainties of one model are one: its fit, equal
    models, or the same distribution of each of the same parameters (by
    their quantiles)."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(
            a[name] is b[name]
            or np.allclose(
                _quantiles_at(a[name], _AT, "", name),
                _quantiles_at(b[name], _AT, "", name),
                rtol=1e-9,
                atol=0.0,
            )
            for name in a
        )
    if isinstance(a, (str, Mapping)) or isinstance(b, (str, Mapping)):
        return isinstance(a, str) and isinstance(b, str)  # "fit", both
    return len(a) == len(b) and all(map(_same, a, b))


# -- the inputs and their draws ----------------------------------------------


class _Inputs(NamedTuple):
    """The uncertain inputs of a fault ``tree``, checked: its events that
    are not repaired (as ``checked_sources`` gives them), its repaired
    events' (``_repairable_uncertainty.Source``), and its common-cause
    groups' models."""

    tree: FaultTree
    events: List[Tuple[Any, tuple, Any]]
    repaired: List[_repairable_uncertainty.Source]
    groups: Dict[int, Tuple[Any, Any]]


def _inputs(tree: FaultTree, uncertainty) -> _Inputs:
    """The inputs of a fault ``tree`` that ``uncertainty`` gives."""
    own, repaired = tree._split_uncertainty(uncertainty)
    events, groups = tree._uncertain_events(own)
    warn_half_named(events, tree._event_models(), _label)
    sources: List[_repairable_uncertainty.Source] = []
    if repaired:
        sources, groups = _repairable_uncertainty.sources(
            tree._repaired, repaired
        )
    return _Inputs(tree, events, sources, groups)


def _by_default(tree: FaultTree) -> Dict[Hashable, Any]:
    """What is drawn of a fault ``tree`` when nothing is given: what it
    carries, and every other event whose model is a fit, from its fit."""
    fits: Dict[Hashable, Any] = dict(
        fitted_together(tree._event_models(), kind="event")
    )
    if tree.is_repairable:
        fits.update(_repairable_uncertainty.by_default(tree._repaired))
    return with_fits(tree.uncertainty, fits, tree.events)


def _uncertain(tree, uncertainty) -> Tuple[_Inputs, Any]:
    """The uncertain inputs of an event ``tree`` (see ``EventTree.outcome_
    frequencies_uncertainty``), checked: its events', and the initiating
    event's, the distribution of its frequency or the inputs of its fault
    tree, None where it is certain."""
    initiator: Any = None
    if uncertainty is None:
        events = _by_default(tree._pool)
        if not tree._has_own_frequency:
            through = _by_default(tree.initiator)
            initiator = _inputs(tree.initiator, through) if through else None
        elif None in tree.uncertainty:
            initiator = _frequency(tree, tree.uncertainty[None])
        if not events and initiator is None:
            raise ValueError(
                "No event's model is a surpyval fit with a parameter "
                "covariance, or a Bayesian fit, and the event tree and its "
                "headings' trees carry no uncertainty, which it is drawn "
                "from by default: give the uncertain events, uncertainty="
                "{event: {'p': distribution}} for one given as a "
                "probability, say, and {None: {'frequency': distribution}} "
                "for the initiating event."
            )
    elif isinstance(uncertainty, Mapping) and uncertainty:
        events = dict(uncertainty)
        if None in events:
            initiator = _frequency(tree, events.pop(None))
    else:
        raise ValueError(
            "Give the uncertain events: uncertainty={event: {'p': "
            "distribution}}, for example, and {None: {'frequency': "
            "distribution}} for the initiating event; got "
            f"{uncertainty!r}."
        )
    return _inputs(tree._pool, events), initiator


def _drawn(
    inputs: _Inputs, n: int, source
) -> Tuple[Dict[Hashable, list], list]:
    """``n`` plausible models of each uncertain event of a fault tree (a
    repaired one's specs), and its common-cause groups in each draw (None
    where they are certain)."""
    tree = inputs.tree
    drawn: Dict[Hashable, list] = {}
    for _, members, spec in inputs.events:
        first = tree._event_model(members[0])
        models = draw_models(first, spec, n, source, _label(members))
        for event in members:
            drawn[event] = carried(models, first, tree._event_model(event))
    if not (inputs.repaired or inputs.groups):
        return drawn, [None] * n
    diagram = tree._repaired
    roles, groups = _repairable_uncertainty._drawn(
        diagram, inputs.repaired, inputs.groups, n, source
    )
    changes = [
        _repairable_uncertainty.changes(
            diagram, inputs.repaired, roles, groups, i
        )
        for i in range(n)
    ]
    for event in changes[0]["components"]:
        drawn[event] = [changed["components"][event] for changed in changes]
    return drawn, [changed.get("ccf_groups") for changed in changes]


def _drawn_frequencies(initiator, n: int, source) -> Optional[np.ndarray]:
    """``n`` plausible frequencies of the initiating event, None where it is
    certain."""
    if initiator is None:
        return None
    if not isinstance(initiator, _Inputs):
        values = _quantiles(
            initiator, n, source, "The initiating event", "frequency"
        )
        if not (np.isfinite(values).all() and (values >= 0.0).all()):
            raise ValueError(
                "The initiating event: the distribution for 'frequency' "
                "gives values that are not finite frequencies, 0 or more."
            )
        return values
    tree = initiator.tree
    drawn, groups = _drawn(initiator, n, source)
    frequencies = []
    for i in range(n):
        args = tree._init_args
        for event, models in drawn.items():
            args["events"][event] = tree._as_event(event, models[i])
        if groups[i] is not None:
            args["ccf_groups"] = groups[i]
        frequencies.append(FaultTree(**args).system_failure_frequency())
    return np.array(frequencies)


def _bands(inputs: _Inputs) -> List[str]:
    """What the draws of each of a fault tree's inputs are of (see
    ``uncertainty.band``)."""
    kinds = [
        input_band(inputs.tree._event_model(members[0]), spec)
        for _, members, spec in inputs.events
    ]
    if inputs.repaired or inputs.groups:
        kinds.append(
            _repairable_uncertainty.band_of(
                inputs.tree._repaired, inputs.repaired, inputs.groups
            )
        )
    return kinds


# -- the frequencies' spread -------------------------------------------------


def _samples(
    tree, t, uncertainty, n_draws, seed, sampling
) -> Tuple[Dict[tuple, np.ndarray], str]:
    """Each sequence's frequency in every draw, a row a draw in the shape
    of ``t``, and what the band over the draws is."""
    n = check_draws(n_draws)
    events, initiator = _uncertain(tree, uncertainty)
    times, shape = tree._pool._times(t)
    # The initiating event last, so that the events' draws are the same
    # whether or not it is certain.
    (drawn, _), rates = draw_with(
        lambda count, source: (
            _drawn(events, count, source),
            _drawn_frequencies(initiator, count, source),
        ),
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
        rows = [_outcomes(event, model, times) for model in models]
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
    kinds = _bands(events)
    if isinstance(initiator, _Inputs):
        kinds += _bands(initiator)
    elif initiator is not None:
        kinds.append(GIVEN)
    return out, band(kinds)


def _spread(nominal, samples: Mapping, kind: str, what: str) -> Any:
    """``nominal``, a result of the tree's own models, with the frequency
    of each ``what`` as the spread of its ``samples``."""
    warn_if_few(
        np.stack(list(samples.values()), axis=-1),
        f"frequency of at least one {what}",
    )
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
    return _spread(tree.sequence_frequencies(t), samples, kind, "sequence")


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
        "outcome",
    )


def expected_consequence(tree, t, uncertainty, of, n_draws, seed, sampling):
    """See ``EventTree.expected_consequence_uncertainty``."""
    # (What it needs first, before anything is drawn.)
    nominal = tree.expected_consequence(t, of=of)
    each = outcome_frequencies(tree, t, uncertainty, n_draws, seed, sampling)
    frequencies = each.frequencies
    kind = next(iter(frequencies.values())).band
    parts = {
        outcome: frequencies[outcome].samples * cost
        for outcome, cost in nominal.consequences.items()
    }
    total = np.sum(list(parts.values()), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = {outcome: part / total for outcome, part in parts.items()}

    def spread(samples: np.ndarray, value: Any) -> UncertaintyResult:
        return UncertaintyResult(
            samples=samples, nominal=value, n_draws=len(samples), band=kind
        )

    return dataclasses.replace(
        nominal,
        total=spread(total, nominal.total),
        contributions={
            outcome: spread(part, nominal.contributions[outcome])
            for outcome, part in parts.items()
        },
        shares={
            outcome: spread(share, nominal.shares[outcome])
            for outcome, share in shares.items()
        },
        frequencies=frequencies,
    )
