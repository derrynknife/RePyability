"""A fault tree as an Open-PSA Model Exchange Format (MEF) document.

The MEF (version 2.0d) holds static fault trees: gates ``or``, ``and``,
``atleast`` (k-out-of-n) and ``not``, basic events with a probability or
a time-dependent expression of the mission time (``exponential``,
``Weibull``) or of a repaired or tested component (``GLM``,
``periodic-test``), and common-cause groups (the beta-factor, MGL,
alpha-factor and phi-factor models).
It has
no dynamic gates, so a tree with PAND, SPARE or SEQ gates is refused; an
FDEP gate is exported as its static equivalent (each event it forces an OR
of the event and its triggers), which is exact.

A number that is uncertain is written as a random deviate (``_DEVIATES``),
whose value is its mean: a tree's ``uncertainty`` is written and read as
them. The format draws a parameter once for every use of it, so the events
that share a draw are written over one parameter, and read back together.

Names in the MEF are identifiers (letters, digits, ``-`` and ``_``,
starting with a letter): a name that is not one is made one, and the name
as given is kept as the element's ``label``.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import comb
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy.special import ndtri

#: The prefix of a common-cause group's attribute that keeps the name of
#: a member that had to be made an identifier.
_MEMBER_LABEL = "label-"


class _Group(NamedTuple):
    """A common-cause group's place among the tree's, to name it by."""

    place: int


class _Shared(NamedTuple):
    """An uncertain number of an event that others share, to name the
    document's parameter for it by."""

    event: Hashable
    role: str
    name: str


def _identifiers(names: List[Hashable]) -> Dict[Hashable, str]:
    """An MEF identifier for each name, unique (case-insensitively, as
    some tools compare them)."""
    out: Dict[Hashable, str] = {}
    taken: set = set()
    for name in names:
        if isinstance(name, _Group):
            base = f"ccf-group-{name.place + 1}"
        elif isinstance(name, _Shared):
            base = _base(f"{name.event}-{name.name}")
        else:
            base = _base(str(name))
        candidate, n = base, 1
        while candidate.lower() in taken:
            n += 1
            candidate = f"{base}-{n}"
        taken.add(candidate.lower())
        out[name] = candidate
    return out


def _base(text: str) -> str:
    """The MEF identifier made of ``text``, before it is made unique."""
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "x"
    return base if base[0].isalpha() else "x_" + base


def _number(x: float) -> str:
    return quoteattr(repr(float(x)))


def _float(x: float) -> str:
    return f"<float value={_number(x)}/>"


#: The confidence level the lognormal's error factor is written at.
_LEVEL = 0.95


class _Deviate(NamedTuple):
    """One of the format's random deviates: the numbers of arguments it
    takes, its mean and its distribution (surpyval's; None for one that
    does not spread, a certain number) from them, and the arguments that
    give a distribution of that name, from its mean and its parameters."""

    takes: Tuple[int, ...]
    read: Callable[..., Tuple[float, Any]]
    distribution: str
    written: Callable[..., Tuple[float, ...]]


def _uniform(lower: float, upper: float) -> Tuple[float, Any]:
    from surpyval import Uniform

    spreads = lower != upper
    return (lower + upper) / 2.0, (
        Uniform.from_params([lower, upper]) if spreads else None
    )


def _normal(mean: float, sd: float) -> Tuple[float, Any]:
    from surpyval import Normal

    return mean, Normal.from_params([mean, sd]) if sd != 0.0 else None


def _lognormal(*args: float) -> Tuple[float, Any]:
    """From its mean, its error factor and the factor's confidence level,
    or from the mean and the standard deviation of its logarithm."""
    from surpyval import LogNormal

    from repyability.rbd.uncertainty import error_factor

    if len(args) == 3:
        mean, ef, level = args
        spread = (
            None if ef == 1.0 else error_factor(ef, mean=mean, level=level)
        )
        return mean, spread
    mu, sigma = args
    return float(np.exp(mu + sigma**2 / 2.0)), (
        LogNormal.from_params([mu, sigma]) if sigma != 0.0 else None
    )


def _gamma(shape: float, scale: float) -> Tuple[float, Any]:
    from surpyval import Gamma

    return shape * scale, Gamma.from_params([shape, 1.0 / scale])


def _beta(alpha: float, beta: float) -> Tuple[float, Any]:
    from surpyval import Beta

    return alpha / (alpha + beta), Beta.from_params([alpha, beta])


_DEVIATES: Dict[str, _Deviate] = {
    "uniform-deviate": _Deviate(
        (2,), _uniform, "Uniform", lambda mean, a, b: (a, b)
    ),
    "normal-deviate": _Deviate(
        (2,), _normal, "Normal", lambda mean, mu, sigma: (mu, sigma)
    ),
    "lognormal-deviate": _Deviate(
        (2, 3),
        _lognormal,
        "LogNormal",
        lambda mean, mu, sigma: (
            mean,
            float(np.exp(ndtri(_LEVEL) * sigma)),
            _LEVEL,
        ),
    ),
    "gamma-deviate": _Deviate(
        (2,), _gamma, "Gamma", lambda mean, shape, rate: (shape, 1.0 / rate)
    ),
    "beta-deviate": _Deviate(
        (2,), _beta, "Beta", lambda mean, alpha, beta: (alpha, beta)
    ),
}


#: What to do with an uncertainty the format cannot hold.
_WITHOUT = (
    "or pass t to write every event's probability at that time as a "
    "number alone, without its uncertainty"
)


def _deviate_text(distribution, value: float, what: str) -> str:
    """The MEF deviate of ``distribution``, that of ``what``, whose own
    ``value`` must be its mean: the format gives an uncertain number no
    other value."""
    from repyability.rbd._model_utils import parametric_spec

    spec = parametric_spec(distribution)
    written = {d.distribution: (tag, d) for tag, d in _DEVIATES.items()}
    if spec is None or spec.extras or spec.cls.name not in written:
        shown = type(distribution).__name__ if spec is None else spec.cls.name
        raise NotImplementedError(
            f"{what} is drawn from a distribution ({shown}) the format has "
            f"no deviate for: give it one of surpyval's {', '.join(written)}"
            f" (with no offset), {_WITHOUT}."
        )
    mean = float(distribution.mean())
    if not np.isclose(value, mean, rtol=1e-9, atol=0.0):
        raise NotImplementedError(
            f"{what} is {value!r}, and the mean of its distribution is "
            f"{mean!r}: the format gives an uncertain number its mean as its "
            "value. Build the tree with the distribution's mean() as the "
            f"number, {_WITHOUT}."
        )
    tag, deviate = written[spec.cls.name]
    numbers = deviate.written(value, *spec.params)
    return f"<{tag}>{''.join(_float(x) for x in numbers)}</{tag}>"


class _Numbers:
    """How the numbers of a tree's events and common-cause groups are
    written: as their values, or, where the tree carries the uncertainty
    of one, as its deviate, given once as a parameter of the document
    where events (or groups) share its draws."""

    def __init__(self, tree):
        #: The shared numbers' names, for ``ids`` to be made of.
        self.shared: List[_Shared] = []
        self.ids: Dict[Hashable, str] = {}
        #: The definitions of those used, by name.
        self.parameters: Dict[_Shared, str] = {}
        self._drawn: Dict[Tuple[Hashable, str, str], Tuple[Any, Any]] = {}
        self._factors: Dict[int, Dict[str, Any]] = {}
        if tree is None:
            return
        events, groups = tree._uncertain_inputs()
        group_of = {
            m: i for i, g in enumerate(tree.ccf_groups) for m in g.members
        }
        for members, specs in events:
            # A group's members have one distribution in the document.
            places = {group_of.get(m, (m,)) for m in members}
            for role, spec in specs.items():
                self._require_distributions(spec, f"Event {members[0]!r}")
                for name, distribution in spec.items():
                    shared = None
                    if len(places) > 1:
                        shared = _Shared(members[0], role, name)
                        self.shared.append(shared)
                    for m in members:
                        self._drawn[m, role, name] = (distribution, shared)
        for i, spec in groups.items():
            where = f"Common-cause group {list(tree.ccf_groups[i].members)}"
            self._require_distributions(spec, where)
            self._factors[i] = dict(spec)

    @staticmethod
    def _require_distributions(spec, what: str) -> None:
        if not isinstance(spec, Mapping):
            given = (
                "its fit ('fit')"
                if isinstance(spec, str)
                else "a list of models"
            )
            raise NotImplementedError(
                f"{what} is drawn from {given}, and the format gives an "
                "uncertain number a distribution of its own: give "
                "distributions over the parameters, {parameter name: "
                f"distribution}}, {_WITHOUT}."
            )

    def event(self, event: Hashable, role: str, name: str, value: float):
        """The expression of an event's number ``name``, of its model in
        ``role``."""
        if (event, role, name) not in self._drawn:
            return _float(value)
        distribution, shared = self._drawn[event, role, name]
        what = f"The {name} of event {event!r}"
        if shared is None:
            return _deviate_text(distribution, value, what)
        if shared not in self.parameters:
            self.parameters[shared] = _deviate_text(distribution, value, what)
        return f"<parameter name={quoteattr(self.ids[shared])}/>"

    def factor(self, group: int, name: Optional[str], value: float) -> str:
        """The expression of the factor ``name`` of a common-cause
        group's model (None for one the format scales)."""
        given = self._factors.get(group, {})
        if name is None and given:
            raise NotImplementedError(
                "The uncertainty of an AlphaFactor cannot be written: the "
                "format draws every alpha factor and scales them to sum to "
                "1, where alpha_1 here takes what the others leave. Give "
                f"the group as an MGL, {_WITHOUT}."
            )
        if name not in given:
            return _float(value)
        return _deviate_text(given[name], value, f"The common-cause {name}")

    def definitions(self) -> List[str]:
        """The ``<define-parameter>`` of each number that events share, of
        those written so far, a line each."""
        return [
            f"    <define-parameter name={quoteattr(self.ids[shared])}>"
            f"{deviate}</define-parameter>"
            for shared, deviate in self.parameters.items()
        ]


def _expression(
    event: Hashable, model, t: Optional[float], numbers: _Numbers
) -> str:
    """The MEF expression of an event's probability (of a repaired or
    tested event, its unavailability), its ``numbers`` written as they
    say."""
    from surpyval import Weibull

    from repyability.rbd._model_utils import life_parameters, parametric_spec

    if isinstance(model, float):
        return numbers.event(event, "reliability", "p", model)
    if isinstance(model, dict):
        return _repaired_expression(event, model, numbers)
    if t is not None:
        return _float(float(np.ravel(model.ff(t))[0]))
    spec = parametric_spec(model)
    if spec is not None and spec.names == ["p"]:
        return numbers.event(event, "reliability", "p", spec.params[0])
    # A life's rate or scale, a hazard ratio folded in (life_parameters).
    plain = life_parameters(model)
    if plain is not None and plain[0] == "Exponential":
        rate = numbers.event(event, "reliability", "failure_rate", plain[1][0])
        return f"<exponential>{rate}<system-mission-time/></exponential>"
    offset = None
    if plain is not None and plain[0] == "Weibull":
        (alpha, beta), offset = plain[1], 0.0
    elif (
        spec is not None
        and spec.cls is Weibull
        and set(spec.extras) == {"gamma"}
    ):
        # A Weibull with an offset (and no ratio), from its offset.
        (alpha, beta), offset = spec.params, spec.extras["gamma"]
    if offset is not None:
        return (
            f"<Weibull>{numbers.event(event, 'reliability', 'alpha', alpha)}"
            f"{numbers.event(event, 'reliability', 'beta', beta)}"
            f"{_float(offset)}<system-mission-time/></Weibull>"
        )
    raise NotImplementedError(
        f"The model of event {event!r} has no Open-PSA expression (the "
        "format writes probabilities, and exponential and Weibull lives "
        "over the mission time): pass t to export every event's "
        "probability at that time."
    )


#: The keys of a tested event's ``"inspection"`` the format holds.
_TEST_KEYS = ("interval", "offset", "duration")


def _rate(event: Hashable, model, what: str) -> float:
    """The rate of an exponential ``model``, the event's ``what``; refused
    for any other model."""
    from repyability.rbd._model_utils import distribution_name, life_parameters

    plain = life_parameters(model)
    if plain is None or plain[0] != "Exponential":
        kind = distribution_name(model) or type(model).__name__
        raise NotImplementedError(
            f"Repaired event {event!r}: its {what} is a {kind}, and the "
            "format's repaired and tested events (GLM, periodic-test) "
            "have exponential lives and repairs: pass t to export each "
            "event's unavailability at that time."
        )
    return plain[1][0]


def _repaired_expression(
    event: Hashable, spec: dict, numbers: _Numbers
) -> str:
    """The MEF expression of a repaired or tested event's unavailability
    over the mission time: ``GLM`` for one repaired as it fails, and
    ``periodic-test`` for a hidden failure found by tests (4 arguments
    with an instant repair, 5 with an exponential one, and 11 for tests
    that take a fixed time)."""
    lam = numbers.event(
        event,
        "reliability",
        "failure_rate",
        _rate(event, spec["reliability"], "life"),
    )
    repair = spec["repairability"]
    instant = isinstance(repair, str) and repair == "instant"
    mu = (
        None
        if instant
        else numbers.event(
            event,
            "repairability",
            "failure_rate",
            _rate(event, repair, "repair time"),
        )
    )
    test = spec.get("inspection")
    time = "<system-mission-time/>"

    def floats(*values: float) -> str:
        return "".join(_float(v) for v in values)

    if test is None:
        if mu is None:
            raise NotImplementedError(
                f"Repaired event {event!r} is repaired at once, so it is "
                "never down: the format's GLM takes a repair rate. Give "
                "it an exponential repair time, or leave it out."
            )
        return f"<GLM>{floats(0.0)}{lam}{mu}{time}</GLM>"
    from repyability.rbd._spec import _validate_inspection

    extra = sorted(map(str, set(test) - set(_TEST_KEYS)))
    if extra:
        raise NotImplementedError(
            f"Tested event {event!r}: its inspection has {extra}, which "
            "the format's periodic-test does not hold (it has the "
            f"interval, the first test and a fixed test time: "
            f"{', '.join(_TEST_KEYS)}). Pass t to export each event's "
            "unavailability at that time."
        )
    schedule, _ = _validate_inspection(event, test)
    tau = schedule.interval
    theta = schedule.offset or tau
    duration = test.get("duration")
    if schedule.duration is None:
        # The 4 arguments with an instant repair, else the 5.
        return (
            f"<periodic-test>{lam}{mu or ''}{floats(tau, theta)}{time}"
            "</periodic-test>"
        )
    if not isinstance(duration, (int, float, np.number)) or isinstance(
        duration, (bool, np.bool_)
    ):
        raise NotImplementedError(
            f"Tested event {event!r}: its test takes a time drawn from "
            f"{duration!r}, and the format's periodic-test takes a fixed "
            "test time. Pass t to export each event's unavailability at "
            "that time."
        )
    if mu is None:
        raise NotImplementedError(
            f"Tested event {event!r} is repaired at once after a test "
            "that takes time, and the format's periodic-test with a test "
            "time takes a repair rate: give the event an exponential "
            "repair time, or pass t to export each event's unavailability "
            "at that time."
        )
    # lambda, lambda* (no failure in a test: the unit does not age), mu,
    # tau, theta, gamma (no failure caused by the test), the test time,
    # x (off line in the test), sigma (every failure found), omega (no
    # bad restart) and the time.
    return (
        f"<periodic-test>{lam}{floats(0.0)}{mu}{floats(tau, theta, 0.0)}"
        f'{floats(float(duration))}<bool value="false"/>{floats(1.0, 0.0)}'
        f"{time}</periodic-test>"
    )


def _ccf_model(group) -> Tuple[str, List[Tuple[int, float]]]:
    """The MEF model of a common-cause group, and its factors by level.

    The format's models split each member's probability of failing ``Q``
    into an independent basic event for each specific set of ``k`` members
    (``Q_k``): the ``BetaFactor``'s (its one shared cause at the level of
    the whole group), the ``MGL``'s (its letters at levels ``2, ..., n``)
    and the ``AlphaFactor``'s (its alpha factors at ``1, ..., n``, in the
    format's non-staggered scheme: staggered ones are written as the
    non-staggered factors that give the same ``Q_k``, ``alpha_k / k``
    scaled). Refused: a split of the failure rate, an ``MGL`` or
    ``AlphaFactor`` with shared causes that exclude each other (the
    default), and any other model."""
    from repyability.rbd.ccf import MGL, AlphaFactor, BetaFactor

    model, n = group.model, len(group.members)
    where = f"Common-cause group {list(group.members)}"
    if getattr(model, "basis", None) == "rate":
        raise NotImplementedError(
            f"{where} splits the members' failure rate (basis='rate'), "
            "and the format's common-cause models split a probability: "
            "the format has no form for it. Pass the model with its "
            "default basis, 'probability', to export the group."
        )
    if isinstance(model, BetaFactor):
        return "beta-factor", [(n, model.beta)]
    if isinstance(model, (MGL, AlphaFactor)):
        if n > 2 and model.shocks != "independent":
            raise NotImplementedError(
                f"{where}: its {type(model).__name__} takes its shared "
                "causes as exclusive (one strikes at most, the default), "
                "where the format takes each set's Q_k as a basic event "
                "of its own, independent of the others; they differ at "
                "second order in Q. Give the model shocks='independent' "
                "to export it."
            )
        if isinstance(model, MGL):
            return "MGL", [(k, v) for k, v in enumerate(model.letters, 2)]
        alphas = list(model.alphas)
        if model.testing == "staggered":
            # Q_k = alpha_k / C(n-1, k-1) Q, which the non-staggered
            # factors alpha_k / k give, as Q_k = k a_k / sum(i a_i) ...
            scaled = [a / k for k, a in enumerate(alphas, 1)]
            alphas = [a / sum(scaled) for a in scaled]
        return "alpha-factor", [(k, v) for k, v in enumerate(alphas, 1)]
    raise NotImplementedError(
        f"{where}: its model {model!r} has no common-cause model in the "
        "format, which has the beta-factor, MGL and alpha-factor models "
        "splitting a probability (BetaFactor, MGL and AlphaFactor here): "
        "give the group one of those, or export the tree without it."
    )


def _label(x: Hashable, ids: Dict[Hashable, str], text: str = "") -> str:
    """The ``<label>`` of ``x``: the ``text``, or else its name where that
    had to be made an identifier."""
    text = text or (str(x) if ids[x] != str(x) else "")
    return f"<label>{_escape(text)}</label>" if text else ""


def _gate_definitions(gates: dict, ids: Dict[Hashable, str]) -> List[str]:
    """The ``<define-gate>`` of each of a tree's ``gates``, a line each,
    its gates and events by their identifiers ``ids``."""
    from repyability.fault_tree import Forced

    def reference(x: Hashable) -> str:
        kind = "gate" if x in gates else "basic-event"
        return f"<{kind} name={quoteattr(ids[x])}/>"

    lines = []
    for g, gate in gates.items():
        inputs = "".join(reference(x) for x in gate.inputs)
        n = len(gate.inputs)
        if gate.kind == "not":
            formula = f"<not>{inputs}</not>"
        elif n == 1:
            formula = inputs
        elif gate.k == 1:
            formula = f"<or>{inputs}</or>"
        elif gate.k == n:
            formula = f"<and>{inputs}</and>"
        else:
            formula = f'<atleast min="{gate.k}">{inputs}</atleast>'
        note = (
            f"{g.event}, or a functional dependency's trigger forcing it"
            if isinstance(g, Forced)
            else ""
        )
        lines.append(
            f"    <define-gate name={quoteattr(ids[g])}>"
            f"{_label(g, ids, note)}{formula}</define-gate>"
        )
    return lines


def to_open_psa(tree, t: Optional[float], name: str) -> str:
    """The MEF document of ``tree`` (see ``FaultTree.to_open_psa``)."""
    from repyability.rbd.ccf import AlphaFactor, parameters

    if tree.is_dynamic:
        kinds = sorted(
            {g.kind.upper() for g in tree._gates.values()}
            & {"PAND", "SPARE", "SEQ"}
        )
        raise NotImplementedError(
            "The Open-PSA Model Exchange Format has no dynamic gates, and "
            f"this tree has {', '.join(kinds)} gate(s): it cannot be "
            "exported. (An FDEP gate alone is, as its static equivalent.) "
            "to_json() saves it for RePyability to read."
        )
    if tree._levels:
        tree._refuse("to_open_psa")
    if tree.is_repairable and tree.ccf_groups:
        raise NotImplementedError(
            "The Open-PSA Model Exchange Format's common-cause groups "
            "split their members' probabilities, and this tree's groups "
            "over repaired events split their failure rates, which the "
            "format cannot hold: convert the tree with "
            "to_repairable_rbd(), or export it without its groups."
        )
    if tree._repairs is not None:
        raise NotImplementedError(
            "The Open-PSA Model Exchange Format has no repair crews: its "
            "events are repaired independently, and this tree's can wait "
            f"for its {tree.repair_crews} crew(s). Export it without "
            "repair_crews."
        )
    members = {}
    models = [_ccf_model(group) for group in tree.ccf_groups]
    for i, group in enumerate(tree.ccf_groups):
        for m in group.members:
            members[m] = i
    events = dict(tree._leaves)
    if tree.is_repairable and t is not None:
        # Each event's unavailability at t, worked out in its own right
        # (a fixed probability's, its own).
        _, down = tree._event_probabilities(np.array([t]))
        events = {e: float(np.ravel(down[e])[0]) for e in events}
    gates = tree._gates
    groups = [_Group(i) for i in range(len(tree.ccf_groups))]
    # At a time, each event is a number alone.
    numbers = _Numbers(tree if t is None else None)
    ids = numbers.ids = _identifiers(
        [name] + list(gates) + list(tree.events) + groups + numbers.shared
    )
    tree_id = ids[name]
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<opsa-mef>",
        f"  <define-fault-tree name={quoteattr(tree_id)}>",
    ] + _gate_definitions(gates, ids)
    for i, group in enumerate(tree.ccf_groups):
        first = group.members[0]
        refs = "".join(
            f"<basic-event name={quoteattr(ids[m])}/>" for m in group.members
        )
        # A member is defined by its group, which has no labels for its
        # members: a name made an identifier is kept as an attribute.
        kept = "".join(
            f"<attribute name={quoteattr(_MEMBER_LABEL + ids[m])} "
            f"value={quoteattr(str(m))}/>"
            for m in group.members
            if ids[m] != str(m)
        )
        model, factors = models[i]
        letters: List[Optional[str]] = (
            [None] * len(factors)
            if isinstance(group.model, AlphaFactor)
            else list(parameters(group.model))
        )
        written = "".join(
            f'<factor level="{level}">{numbers.factor(i, letter, value)}'
            "</factor>"
            for letter, (level, value) in zip(letters, factors)
        )
        lines.append(
            f"    <define-CCF-group name={quoteattr(ids[groups[i]])} "
            f'model="{model}">'
            + (f"<attributes>{kept}</attributes>" if kept else "")
            + f"<members>{refs}</members>"
            "<distribution>"
            f"{_expression(first, tree._leaves[first], t, numbers)}"
            "</distribution>"
            + (
                written
                if len(factors) == 1
                else f"<factors>{written}</factors>"
            )
            + "</define-CCF-group>"
        )
    lines.append("  </define-fault-tree>")
    lines.append("  <model-data>")
    defined = [
        f"    <define-basic-event name={quoteattr(ids[e])}>"
        f"{_label(e, ids)}{_expression(e, model, t, numbers)}"
        "</define-basic-event>"
        for e, model in events.items()
        if e not in members
    ]
    lines.extend(numbers.definitions())
    lines.extend(defined)
    lines.append("  </model-data>")
    lines.append("</opsa-mef>")
    return "\n".join(lines) + "\n"


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# -- reading ----------------------------------------------------------------

#: What the reader does not take, by element name, with the reason.
_REFUSED = {
    **dict.fromkeys(
        ("GLM", "periodic-test"),
        "it is read as a basic event's whole expression of the mission "
        "time (a repaired or tested event, its last argument "
        "<system-mission-time/> and the others constants), not inside "
        "another expression",
    ),
    **dict.fromkeys(
        ("iff", "imply", "cardinality"),
        "the reader takes the gates or, and, atleast, not, nand, nor and "
        "xor: write the formula with them",
    ),
    **dict.fromkeys(
        _DEVIATES,
        "a deviate is read as the whole of an event's probability, as a "
        "parameter of its <exponential> or <Weibull> life or a rate of its "
        "<GLM> or <periodic-test> over <system-mission-time/>, or as a "
        "beta-factor or MGL group's <factor>, for the uncertainty methods "
        "to draw; nowhere else. Write the expression as one of these, or "
        "give the deviate's mean as a float",
    ),
    "histogram": "it is a distribution of values worked out elsewhere, "
    "which has none here: give a deviate the reader takes "
    f"({', '.join(_DEVIATES)}), or its mean as a float",
    **dict.fromkeys(
        (
            "define-event-tree",
            "define-initiating-event",
            "define-initiating-event-group",
            "define-sequence",
            "define-branch",
            "define-consequence",
            "define-consequence-group",
            "define-alignment",
            "define-rule",
            "define-substitution",
        ),
        "a FaultTree is one fault tree: read an event tree's model with "
        "EventTree.from_open_psa, whose headings are its fault trees",
    ),
    **dict.fromkeys(
        ("define-extern-function", "extern-function"),
        "an external function is code the document cannot carry",
    ),
    "define-component": "a fault tree's components are not read: define "
    "the gates and events in the fault tree itself",
    "constant": "a constant in a formula is not read: use a house-event",
}

#: The MEF's common-cause models, all read.
_CCF_MODELS = ("beta-factor", "MGL", "alpha-factor", "phi-factor")
_GATES = ("or", "and", "atleast", "not", "nand", "nor", "xor")
_REFERENCES = ("gate", "basic-event", "house-event", "event")
_ARITHMETIC: Dict[str, Tuple[Optional[int], Callable[..., float]]] = {
    "neg": (1, lambda a: -a),
    "abs": (1, abs),
    "exp": (1, np.exp),
    "log": (1, np.log),
    "sqrt": (1, np.sqrt),
    "add": (None, lambda *a: float(np.sum(a))),
    "sub": (2, lambda a, b: a - b),
    "mul": (None, lambda *a: float(np.prod(a))),
    "div": (2, lambda a, b: a / b),
    "pow": (2, lambda a, b: a**b),
}


def _refuse(element: str, where: str) -> None:
    raise NotImplementedError(
        f"{where}: <{element}> is not read: {_REFUSED[element]}."
    )


class _Expression(NamedTuple):
    """An expression of the document: its value at a mission time, and
    whether it depends on it."""

    at: Any  # Callable[[Optional[float]], float]
    timed: bool


@dataclass(eq=False)
class _Uncertain:
    """An uncertain number of the document, a random deviate: drawn once
    for everything that uses it, so one object for one element."""

    distribution: Any
    where: str


#: Where the failure rate and the repair rate are among the constants of a
#: repaired or tested event's expression, by how many it has.
_RATES: Dict[str, Dict[int, Tuple[int, ...]]] = {
    "GLM": {3: (1, 2)},
    "periodic-test": {3: (0,), 4: (0, 1), 10: (0, 2)},
}


def _document(source) -> str:
    """The MEF document ``source`` gives: its text, a path to a file
    holding it, or a file opened for reading."""
    from pathlib import Path

    if hasattr(source, "read"):
        source = source.read()
    if isinstance(source, bytes):
        source = source.decode("utf-8")
    if isinstance(source, str) and source.lstrip("﻿ \t\r\n").startswith("<"):
        return source
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(
                f"{str(source)!r} is neither an Open-PSA document (XML, "
                "starting with '<') nor a file."
            )
        return path.read_bytes().decode("utf-8")
    raise TypeError(
        "Give an Open-PSA document as its text, a path to a file, or a "
        f"file, not a {type(source).__name__}."
    )


def _parsed(text: str):
    """The document's root element, once it is known to declare no
    document type or entity (the input is untrusted: an entity can expand
    without bound or read a file)."""
    from xml.etree import ElementTree
    from xml.parsers import expat

    def declared(*args):
        raise ValueError(
            "The document declares a document type (<!DOCTYPE ...>) or an "
            "entity, which is not read, as an entity can expand without "
            "bound or read a file: remove the declaration (an Open-PSA "
            "document needs none)."
        )

    checker = expat.ParserCreate()
    checker.StartDoctypeDeclHandler = declared
    checker.EntityDeclHandler = declared
    try:
        checker.Parse(text.lstrip("﻿"), True)
        root = ElementTree.fromstring(text.lstrip("﻿"))
    except (expat.ExpatError, ElementTree.ParseError) as error:
        raise ValueError(f"Not a well-formed XML document: {error}.") from None
    if root.tag != "opsa-mef":
        raise ValueError(
            f"Not an Open-PSA document: its root is <{root.tag}>, not "
            "<opsa-mef>."
        )
    return root


def _restored(ids: Dict[str, Optional[str]]) -> Dict[str, Hashable]:
    """Each identifier's name: its label where the label is what the
    identifier was made of (as ``_identifiers`` makes them), else the
    identifier itself, and the identifier wherever two would be one."""
    names: Dict[str, Hashable] = {}
    for i, label in ids.items():
        base = None if label is None else _base(label)
        restores = base is not None and (
            i == base or re.fullmatch(re.escape(base) + r"-\d+", i)
        )
        names[i] = label if restores else i
    counts: Dict[Hashable, int] = {}
    for name in names.values():
        counts[name] = counts.get(name, 0) + 1
    return {i: (name if counts[name] == 1 else i) for i, name in names.items()}


class _Reader:
    """The definitions of a document, read into a ``FaultTree``'s gates,
    events and common-cause groups."""

    def __init__(self, root, tree: Optional[str], mission_time):
        self.mission_time = mission_time
        trees = []
        self.parameters: Dict[str, Any] = {}
        self.events: Dict[str, Any] = {}  # id: element (or a group's)
        self.labels: Dict[str, Optional[str]] = {}
        self.groups: list = []
        data = []
        for child in root:
            if child.tag == "define-fault-tree":
                trees.append(child)
            elif child.tag == "model-data":
                data.append(child)
            elif child.tag == "define-CCF-group":
                self._group(child)
            elif child.tag not in ("label", "attributes"):
                self._unknown(child.tag, "The document")
        names = [t.get("name") for t in trees]
        if not trees:
            raise ValueError("The document defines no fault tree.")
        if tree is None:
            if len(trees) > 1:
                raise ValueError(
                    f"The document defines {len(trees)} fault trees, "
                    f"{names}: name the one to read, tree=."
                )
            chosen = trees[0]
        elif tree in names:
            chosen = trees[names.index(tree)]
        else:
            raise ValueError(
                f"The document has no fault tree {tree!r}: it has {names}."
            )
        self.name = chosen.get("name")
        self.gates: Dict[str, Any] = {}
        # A gate is read from the chosen tree; events, parameters and
        # common-cause groups are the document's, whichever tree defines
        # them (the MEF's default, public).
        for owner, child in ((t, c) for t in trees for c in t):
            tag = child.tag
            if tag == "define-gate":
                if owner is chosen:
                    self._define(self.gates, child, "gate")
            elif tag == "define-CCF-group":
                self._group(child)
            elif tag in ("define-basic-event", "define-house-event"):
                self._define(self.events, child, "event")
            elif tag == "define-parameter":
                self._define(self.parameters, child, "parameter")
            elif tag not in ("label", "attributes"):
                self._unknown(tag, "A fault tree")
        for block in data:
            for child in block:
                tag = child.tag
                if tag in ("define-basic-event", "define-house-event"):
                    self._define(self.events, child, "event")
                elif tag == "define-parameter":
                    self._define(self.parameters, child, "parameter")
                elif tag not in ("label", "attributes"):
                    self._unknown(tag, "The model data")
        clash = set(self.gates) & set(self.events)
        if clash:
            raise ValueError(
                f"Name(s) {sorted(clash)} are defined as both gates and "
                "events: rename one of each in the document."
            )
        self.values: Dict[str, _Expression] = {}
        self._resolving: List[str] = []
        #: The deviates' means and what is drawn from each, by element.
        self.deviates: Dict[Any, Tuple[float, Optional[_Uncertain]]] = {}
        #: What is drawn for each event's model (its role, where it is a
        #: repaired event's), by the model's parameter.
        self.drawn: Dict[
            Tuple[Hashable, Optional[str]], Dict[str, _Uncertain]
        ] = {}

    @staticmethod
    def _unknown(tag: str, where: str) -> None:
        if tag in _REFUSED:
            _refuse(tag, where)
        raise ValueError(f"{where} has an element <{tag}>, which is not MEF.")

    def _define(self, into: dict, element, kind: str) -> None:
        name = element.get("name")
        if not name:
            raise ValueError(
                f'A <{element.tag}> has no name: give it name="...".'
            )
        if name in into:
            raise ValueError(
                f"The {kind} {name!r} is defined twice: keep one definition."
            )
        into[name] = element
        if kind != "parameter":
            label = element.find("label")
            self.labels[name] = None if label is None else label.text

    def _group(self, element) -> None:
        name = element.get("name")
        model = element.get("model")
        where = f"Common-cause group {name!r}"
        if model not in _CCF_MODELS:
            raise ValueError(
                f"{where} has model {model!r}, which is not an MEF "
                f"common-cause model ({', '.join(_CCF_MODELS)})."
            )
        kept = {}
        for attribute in element.iterfind("attributes/attribute"):
            key = attribute.get("name") or ""
            if key.startswith(_MEMBER_LABEL):
                kept[key[len(_MEMBER_LABEL) :]] = attribute.get("value")
        members = [m.get("name") for m in element.iterfind("members/*")]
        distribution = element.find("distribution")
        factors = element.findall("factor") + element.findall("factors/factor")
        if len(members) < 2 or distribution is None or not factors:
            raise ValueError(
                f"{where} needs <members> (two or more), a <distribution> "
                "and its model's <factor>s."
            )
        for m in members:
            if m in self.events:
                raise ValueError(
                    f"The event {m!r} is defined twice (as a member of "
                    f"{where.lower()} too): keep one definition."
                )
            self.events[m] = distribution
            self.labels[m] = kept.get(m)
        self.groups.append((members, model, factors, where))

    # -- expressions ------------------------------------------------------

    def _expression(self, element, where: str) -> _Expression:
        tag = element.tag
        if tag in _REFUSED:
            _refuse(tag, where)
        args = [
            self._expression(a, where)
            for a in element
            if a.tag not in ("label", "attributes")
        ]
        timed = any(a.timed for a in args)
        if tag in ("float", "int", "bool"):
            text = element.get("value", "")
            try:
                value = (
                    float({"true": 1, "false": 0}[text])
                    if tag == "bool"
                    else float(text)
                )
            except (KeyError, ValueError):
                raise ValueError(
                    f"{where}: <{tag} value={text!r}> is not a number."
                ) from None
            return _Expression(lambda t: value, False)
        if tag == "system-mission-time":
            return _Expression(lambda t: t, True)
        if tag == "parameter":
            return self._parameter(element.get("name"), where)
        lives: Dict[str, Tuple[Optional[int], Callable[..., float]]] = {
            "exponential": (2, _exponential),
            "Weibull": (4, _weibull),
        }
        n, f = {**lives, **_ARITHMETIC}.get(tag, (-1, _unknown_function))
        if f is _unknown_function:
            raise ValueError(
                f"{where}: <{tag}> is not an expression the reader takes "
                "(float, int, bool, parameter, system-mission-time, "
                "exponential, Weibull and arithmetic: "
                f"{', '.join(_ARITHMETIC)})."
            )
        if (n is None and not args) or (n is not None and len(args) != n):
            raise ValueError(
                f"{where}: <{tag}> takes {n or 'one or more'} argument(s), "
                f"got {len(args)}."
            )
        return _Expression(lambda t: f(*(a.at(t) for a in args)), timed)

    def _parameter(self, name: str, where: str) -> _Expression:
        if name in self.values:
            return self.values[name]
        if name not in self.parameters:
            raise ValueError(
                f"{where} uses the parameter {name!r}, which the document "
                "does not define: add its <define-parameter>."
            )
        if name in self._resolving:
            loop = self._resolving[self._resolving.index(name) :] + [name]
            raise ValueError(
                f"The parameters form a loop, {' -> '.join(loop)}: define "
                "one of them by a value."
            )
        self._resolving.append(name)
        body = [
            e
            for e in self.parameters[name]
            if e.tag not in ("label", "attributes")
        ]
        if len(body) != 1:
            raise ValueError(
                f"The parameter {name!r} needs one expression, has "
                f"{len(body)}."
            )
        value = self._expression(body[0], f"Parameter {name!r}")
        self._resolving.pop()
        self.values[name] = value
        return value

    def _uncertain(
        self, element, where: str
    ) -> Tuple[float, Optional[_Uncertain]]:
        """The value of an expression that must be a constant, and what it
        is drawn from where it is a deviate (its value is then the
        deviate's mean, as the format has it)."""
        element = self._through(element)
        if element.tag not in _DEVIATES:
            return self._constant(element, where), None
        if element not in self.deviates:
            tag = element.tag
            args = [
                self._constant(a, f"{where}, its <{tag}>")
                for a in element
                if a.tag not in ("label", "attributes")
            ]
            takes, read = _DEVIATES[tag].takes, _DEVIATES[tag].read
            if len(args) not in takes:
                raise ValueError(
                    f"{where}: <{tag}> takes {' or '.join(map(str, takes))} "
                    f"arguments, got {len(args)}."
                )
            try:
                mean, spread = read(*args)
            except (TypeError, ValueError, ZeroDivisionError) as error:
                raise ValueError(
                    f"{where}: the numbers {args} of its <{tag}> are not "
                    f"valid: {error}"
                ) from None
            self.deviates[element] = float(mean), (
                None if spread is None else _Uncertain(spread, where)
            )
        return self.deviates[element]

    def _parameters(
        self, name: Hashable, role: Optional[str], named: Dict[str, Any], where
    ) -> List[float]:
        """The values of the parameters of an event's model (in ``role``),
        ``named`` giving each one's expression; what those that are
        uncertain are drawn from is kept (``drawn``)."""
        values = []
        for parameter, element in named.items():
            value, uncertain = self._uncertain(element, where)
            values.append(value)
            if uncertain is not None:
                drawn = self.drawn.setdefault((name, role), {})
                drawn[parameter] = uncertain
        return values

    def _timed(self, element, where: str) -> bool:
        """Whether an expression depends on the mission time."""
        if self._through(element).tag in _DEVIATES:
            return False
        return self._expression(element, where).timed

    def _constant(self, element, where: str) -> float:
        value = self._expression(element, where)
        if value.timed:
            raise ValueError(
                f"{where} depends on the mission time, where a constant "
                "is needed."
            )
        return float(value.at(None))

    def _through(self, element):
        """``element``, or the expression the parameter it is names."""
        seen = []
        while element.tag == "parameter":
            name = element.get("name")
            if name not in self.parameters or name in seen:
                return element
            seen.append(name)
            body = [
                e
                for e in self.parameters[name]
                if e.tag not in ("label", "attributes")
            ]
            if len(body) != 1:
                return element
            element = body[0]
        return element

    def model(self, event: str, name: Hashable):
        """The event's model: a probability, or a surpyval model for an
        exponential or Weibull life over the mission time."""
        import surpyval as surv

        element = self.events[event]
        where = f"Event {name!r}"
        if element.tag == "define-house-event":
            constant = element.find("constant")
            text = "false" if constant is None else constant.get("value")
            if text not in ("true", "false"):
                raise ValueError(
                    f"House event {name!r}: its constant must be true or "
                    f"false, got {text!r}."
                )
            return 1.0 if text == "true" else 0.0
        body = [e for e in element if e.tag not in ("label", "attributes")]
        if len(body) != 1:
            raise ValueError(
                f"{where} needs one expression for its probability, has "
                f'{len(body)}: give it, e.g. <float value="0.01"/>.'
            )
        expression = self._through(body[0])
        args = [
            self._through(a)
            for a in expression
            if a.tag not in ("label", "attributes")
        ]
        if expression.tag in ("GLM", "periodic-test"):
            return self._repaired(expression, args, name, where)
        if expression.tag in _DEVIATES:
            return self._parameters(name, None, {"p": expression}, where)[0]
        life = {"exponential": 2, "Weibull": 4}.get(expression.tag)
        if (
            life == len(args)
            and args[-1].tag == "system-mission-time"
            and not any(self._timed(a, where) for a in args[:-1])
        ):
            names = ("failure_rate",) if life == 2 else ("alpha", "beta")
            params = self._parameters(
                name, None, dict(zip(names, args)), where
            )
            t0 = 0.0 if life == 2 else self._constant(args[2], where)
            try:
                if life == 2:
                    return surv.Exponential.from_params(params)
                extras = {"gamma": t0} if t0 != 0.0 else {}
                return surv.Weibull.from_params(params, **extras)
            except (ValueError, TypeError) as error:
                given = params if life == 2 else params + [t0]
                raise ValueError(
                    f"{where}: its {expression.tag} parameters {given} "
                    f"are not a valid life: {error}"
                ) from None
        value = self._expression(body[0], where)
        if value.timed and self.mission_time is None:
            raise ValueError(
                f"{where}: its probability is an expression of the mission "
                "time other than an exponential or Weibull life, which has "
                "no model: pass mission_time to read it at that time."
            )
        return float(value.at(self.mission_time))

    def _repaired(
        self, expression, args: list, name: Hashable, where: str
    ) -> Any:
        """The component spec of a repaired event (``GLM``) or a tested
        one (``periodic-test``), where the expression is one: refused,
        saying why, where it is not. (One never repaired is the life.)"""
        import surpyval as surv

        tag = expression.tag
        if not (
            args
            and args[-1].tag == "system-mission-time"
            and not any(self._timed(a, where) for a in args[:-1])
        ):
            _refuse(tag, where)
        if len(args) - 1 not in _RATES[tag]:
            raise ValueError(
                f"{where}: <{tag}> takes "
                f"{' or '.join(str(n + 1) for n in _RATES[tag])} arguments, "
                f"got {len(args)}."
            )
        rates = dict(
            zip(_RATES[tag][len(args) - 1], ("reliability", "repairability"))
        )
        values = [
            (
                self._parameters(name, rates[i], {"failure_rate": a}, where)[0]
                if i in rates
                else self._constant(a, where)
            )
            for i, a in enumerate(args[:-1])
        ]

        def rate(value: float, what: str):
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"{where}: the {what} of its <{tag}> must be a "
                    f"positive, finite rate, got {value!r}."
                )
            return surv.Exponential.from_params([value])

        if tag == "GLM":
            gamma, failure, repair = values
            if gamma != 0.0:
                raise NotImplementedError(
                    f"{where}: its <GLM> fails on demand at the start with "
                    f"probability gamma = {gamma!r}, and a repaired event "
                    "here is new (working) at 0, with no component spec "
                    "for a failure at the start: only gamma = 0 is read."
                )
            if repair == 0.0:
                # Never repaired: the exponential life itself.
                if (name, "reliability") in self.drawn:
                    life = self.drawn.pop((name, "reliability"))
                    self.drawn[name, None] = life
                return rate(failure, "failure rate")
            return {
                "reliability": rate(failure, "failure rate"),
                "repairability": rate(repair, "repair rate"),
            }
        mu: Optional[float]
        if len(values) == 3:
            lam, tau, theta = values
            mu, duration = None, 0.0
        elif len(values) == 4:
            lam, mu, tau, theta = values
            duration = 0.0
        else:
            lam, lam_test, mu, tau, theta = values[:5]
            gamma, duration, x, sigma, omega = values[5:]
            fixed = {
                "lambda* (the failure rate in a test: a test here does "
                "not age the unit)": (lam_test, 0.0),
                "gamma (a failure caused by the test)": (gamma, 0.0),
                "x (the unit available in its test: a test here takes "
                "it off line)": (x, 0.0),
                "sigma (the chance that a test finds a failure: a "
                "test here that misses one leaves it to a full test, "
                "which the format has not)": (sigma, 1.0),
                "omega (a bad restart after a test or repair)": (
                    omega,
                    0.0,
                ),
            }
            differ = [
                f"{what} = {value!r}, not {wanted!r}"
                for what, (value, wanted) in fixed.items()
                if value != wanted
            ]
            if differ:
                raise NotImplementedError(
                    f"{where}: its 11-argument <periodic-test> is read "
                    "where it is a tested event's, and it has "
                    + "; ".join(differ)
                    + ". Give the event a component spec in the "
                    "FaultTree instead, or read the document at a "
                    "mission time after replacing the expression by its "
                    "value."
                )
            if not (np.isfinite(duration) and duration >= 0.0):
                raise ValueError(
                    f"{where}: the test time of its <periodic-test> must "
                    f"be a finite time, 0 or more, got {duration!r}."
                )
        if not (np.isfinite(tau) and tau > 0.0):
            raise ValueError(
                f"{where}: the time between tests of its <periodic-test> "
                f"must be positive and finite, got {tau!r}."
            )
        if not (np.isfinite(theta) and theta >= 0.0):
            raise ValueError(
                f"{where}: the time of the first test of its "
                f"<periodic-test> must be a finite time, 0 or more, got "
                f"{theta!r}."
            )
        if theta > tau or (theta == 0.0 and duration > 0.0):
            raise NotImplementedError(
                f"{where}: its <periodic-test> has its first test at "
                f"theta = {theta!r}, with tests every {tau!r}, and a "
                "tested event's first test falls after 0 and within its "
                "first interval (its inspection offset): give the event "
                "a component spec in the FaultTree instead."
            )
        inspection: Dict[str, float] = {"interval": tau}
        if 0.0 < theta < tau:
            inspection["offset"] = theta
        if duration > 0.0:
            inspection["duration"] = duration
        if mu == 0.0:
            raise NotImplementedError(
                f"{where}: its <periodic-test> has a repair rate of 0, so "
                "a failure found is never repaired, which a tested event "
                "here is: give it a repair rate."
            )
        return {
            "reliability": rate(lam, "failure rate"),
            "repairability": (
                "instant" if mu is None else rate(mu, "repair rate")
            ),
            "inspection": inspection,
        }

    # -- formulas ---------------------------------------------------------

    def tree(self, top: Optional[str]):
        """The gates, events, top, common-cause groups and uncertainty to
        build the ``FaultTree`` with."""
        from repyability.rbd.ccf import BetaFactor, CCFGroup

        names = _restored({**self.labels})
        taken = set(names.values())
        gates: Dict[Hashable, tuple] = {}
        used: List[str] = []

        def helper(owner: Hashable) -> Hashable:
            n = 1
            while f"{owner}/{n}" in taken:
                n += 1
            taken.add(f"{owner}/{n}")
            return f"{owner}/{n}"

        def reference(element, owner) -> Hashable:
            tag, name = element.tag, element.get("name")
            kind = self.events[name].tag if name in self.events else None
            if tag in ("gate", "event") and name in self.gates:
                return names[name]
            if (
                (tag == "event" and kind is not None)
                or (tag == "house-event" and kind == "define-house-event")
                or (
                    tag == "basic-event"
                    and kind in ("define-basic-event", "distribution")
                )
            ):
                if name not in used:
                    used.append(name)
                return names[name]
            raise ValueError(
                f"Gate {owner!r} has the input <{tag} name={name!r}>, which "
                "the document does not define as that: define it (a "
                "<define-gate>, <define-basic-event> or "
                "<define-house-event>), or correct the reference."
            )

        def formula(element, owner, name) -> None:
            tag = element.tag
            if tag in _REFUSED:
                _refuse(tag, f"Gate {owner!r}")
            if tag not in _GATES:
                raise ValueError(
                    f"Gate {owner!r} has the formula <{tag}>, which is not "
                    "a gate the reader takes: or, and, atleast, not, nand, "
                    "nor or xor."
                )
            inputs = [
                argument(a, owner)
                for a in element
                if a.tag not in ("label", "attributes")
            ]
            if tag == "or":
                gates[name] = ("or", inputs)
            elif tag == "and":
                gates[name] = ("and", inputs)
            elif tag == "atleast":
                k = element.get("min", "")
                if not k.isdigit():
                    raise ValueError(
                        f'Gate {owner!r}: <atleast> needs min="k", a '
                        f"whole number, got {k!r}."
                    )
                gates[name] = ("vote", int(k), inputs)
            elif tag == "not":
                gates[name] = ("not", inputs)
            elif tag in ("nand", "nor"):
                inner = helper(owner)
                gates[name] = ("not", [inner])
                gates[inner] = ("and" if tag == "nand" else "or", inputs)
            else:  # xor
                if len(inputs) != 2:
                    raise NotImplementedError(
                        f"Gate {owner!r}: <xor> of {len(inputs)} inputs is "
                        "not read, only of two: write it of xor gates of "
                        "two."
                    )
                a, b = inputs
                first, second = helper(owner), helper(owner)
                not_a, not_b = helper(owner), helper(owner)
                gates[name] = ("or", [first, second])
                gates[first] = ("and", [a, not_b])
                gates[second] = ("and", [not_a, b])
                gates[not_a] = ("not", [a])
                gates[not_b] = ("not", [b])

        def argument(element, owner) -> Hashable:
            if element.tag in _REFERENCES:
                return reference(element, owner)
            inner = helper(owner)
            formula(element, owner, inner)
            return inner

        for i, element in self.gates.items():
            body = [e for e in element if e.tag not in ("label", "attributes")]
            if len(body) != 1:
                raise ValueError(
                    f"Gate {names[i]!r} needs one formula, has {len(body)}."
                )
            if body[0].tag in _REFERENCES:
                gates[names[i]] = ("or", [reference(body[0], names[i])])
            else:
                formula(body[0], names[i], names[i])
        top_name = self._top(
            gates, None if top is None else names.get(top, top)
        )
        below = _below(gates, top_name)
        gates = {g: spec for g, spec in gates.items() if g in below}
        events = {
            names[e]: self.model(e, names[e])
            for e in self.events
            if names[e] in below and e in used
        }
        groups = []
        letters: Dict[CCFGroup, Dict[str, _Uncertain]] = {}
        for members, model, factors, where in self.groups:
            kept = [names[m] for m in members if names[m] in events]
            if model == "beta-factor":
                if len(factors) != 1:
                    raise ValueError(
                        f"{where} needs one <factor> (beta), as the "
                        f"beta-factor model has, has {len(factors)}."
                    )
                if len(kept) > 1:
                    beta, drawn = self._factor(factors[0], where)
                    groups.append(CCFGroup(kept, BetaFactor(beta)))
                    if drawn is not None:
                        letters[groups[-1]] = {"beta": drawn}
                continue
            if not kept:
                continue
            if len(kept) < len(members):
                lost = [m for m in members if names[m] not in events]
                raise NotImplementedError(
                    f"{where}: its members {lost} are not below the top "
                    f"event, and an {model} group's members fail together "
                    "in sets of every size, which a group of the others "
                    "alone does not hold: read the tree from a top event "
                    "above every member (top=)."
                )
            found, uncertain = self._ccf_model(
                model, factors, len(kept), where
            )
            groups.append(CCFGroup(kept, found))
            if uncertain:
                letters[groups[-1]] = uncertain
        return (
            gates,
            events,
            top_name,
            groups,
            self._uncertainty(letters, events),
        )

    def _uncertainty(self, letters: dict, events=None) -> Dict[Hashable, Any]:
        """What the models of the ``events`` (by default all those read,
        and the initiating event, None, of an event tree) and the
        common-cause groups' (their ``letters``) are drawn from, as the
        uncertainty methods take it: the events that rest on the same
        deviates together, as the format draws a deviate once for
        everything that uses it. Refused where something else uses one
        too, in another way, for the methods would draw it again for
        that."""
        together: Dict[tuple, list] = {}
        for (event, role), named in self.drawn.items():
            if events is None or event in events:
                key = (role, tuple(named.items()))
                together.setdefault(key, []).append(event)
        out: Dict[Hashable, Any] = {}
        users: Dict[_Uncertain, str] = {}

        def use(uncertain: _Uncertain, user: str) -> Any:
            if uncertain in users:
                raise NotImplementedError(
                    f"{uncertain.where} has a deviate that {users[uncertain]} "
                    f"and {user} use in different ways: the format draws it "
                    "once for both, and the uncertainty methods draw a "
                    "number together only for events that have the same "
                    "model of it. Give each a deviate of its own, which "
                    "draws them apart, or a float."
                )
            users[uncertain] = user
            return uncertain.distribution

        for (role, named), sharing in together.items():
            user = (
                f"events {sharing!r}"
                if len(sharing) > 1
                else (
                    "the initiating event"
                    if sharing == [None]
                    else f"event {sharing[0]!r}"
                )
            )
            spec: Any = {name: use(u, user) for name, u in named}
            key = sharing[0] if len(sharing) == 1 else tuple(sharing)
            if role is None:
                out[key] = spec
            else:
                out.setdefault(key, {})[role] = spec
        for group, uncertain in letters.items():
            user = f"the common-cause group of {list(group.members)}"
            out[group] = {name: use(u, user) for name, u in uncertain.items()}
        return out

    def _factor(
        self, element, where: str
    ) -> Tuple[float, Optional[_Uncertain]]:
        """The value of a ``<factor>``, its one expression, a constant, and
        what it is drawn from where it is a deviate."""
        body = [e for e in element if e.tag not in ("label", "attributes")]
        if len(body) != 1:
            raise ValueError(
                f"{where}: a <factor> needs one expression, has {len(body)}."
            )
        return self._uncertain(body[0], where)

    def _ccf_model(
        self, model: str, factors: list, n: int, where: str
    ) -> Tuple[Any, Dict[str, _Uncertain]]:
        """The MGL, alpha-factor or phi-factor group's model in
        ``repyability.rbd.ccf``, and what an MGL's letters are drawn from:
        each specific set of ``k`` of the ``n``
        members fails, as an independent basic event, with the format's
        ``Q_k``, which ``MGL`` and ``AlphaFactor`` with
        ``shocks="independent"`` give (the default for two members, whose
        one shared cause makes them the same)."""
        from repyability.rbd.ccf import (
            ALPHA_TOLERANCE,
            MGL,
            AlphaFactor,
            parameters,
        )

        first = 2 if model == "MGL" else 1
        levels: Dict[int, float] = {}
        drawn: Dict[int, _Uncertain] = {}
        level = first - 1
        for element in factors:
            given = element.get("level")
            if given is None:
                level += 1
            elif given.isdigit():
                level = int(given)
            else:
                raise ValueError(
                    f'{where}: a <factor level="{given}"> needs a whole '
                    "number."
                )
            if level in levels:
                raise ValueError(
                    f"{where} gives the factor of level {level} twice: "
                    "keep one."
                )
            levels[level], uncertain = self._factor(element, where)
            if uncertain is not None:
                drawn[level] = uncertain
        if drawn and model != "MGL":
            raise NotImplementedError(
                f"{where}: the factors of an {model} group are read as "
                "numbers, not deviates: the format scales the ones it draws "
                "to sum to 1, where an AlphaFactor's alpha_1 takes what the "
                "others leave. Give each its mean as a float."
            )
        wanted = list(range(first, n + 1))
        if sorted(levels) != wanted:
            raise ValueError(
                f"{where}: the {model} model of {n} members needs a factor "
                f"at each level {wanted}, got levels {sorted(levels)}."
            )
        values = [levels[k] for k in wanted]
        shocks = "independent" if n > 2 else None
        if model == "MGL":
            mgl = MGL(*values, shocks=shocks)
            names = dict(zip(wanted, parameters(mgl)))
            return mgl, {names[level]: u for level, u in drawn.items()}
        total = float(np.sum(values))
        if model == "alpha-factor":
            if not total > 0.0:
                raise ValueError(
                    f"{where}: its alpha factors {values} sum to "
                    f"{total!r}; they must sum to more than 0."
                )
            # Q_k is k alpha_k / sum(i alpha_i) / C(n-1, k-1) Q, the same
            # for the factors scaled to sum to 1: the non-staggered model.
            scaled = [v / total for v in values]
            return (
                AlphaFactor(scaled, testing="non-staggered", shocks=shocks),
                {},
            )
        # phi-factor: Q_k = phi_k Q for each specific set of k members, so
        # a member fails through sets of every size with sum_k C(n-1, k-1)
        # phi_k of Q, which the staggered alpha factors C(n-1, k-1) phi_k
        # hold where it is 1.
        alphas = [comb(n - 1, k - 1) * v for k, v in enumerate(values, 1)]
        share = float(np.sum(alphas))
        if abs(share - 1.0) > ALPHA_TOLERANCE:
            raise NotImplementedError(
                f"{where}: its phi factors {values} fail each specific set "
                "of k members with phi_k Q, so a member fails through the "
                f"sets holding it with {share:.6g} Q (the sum of "
                "C(n-1, k-1) phi_k), not Q, which the common-cause models "
                "here (MGL, AlphaFactor) keep: give the group as an MGL or "
                "alpha-factor model."
            )
        return AlphaFactor(alphas, shocks=shocks), {}

    def _top(self, gates: dict, top) -> Hashable:
        """The top gate: ``top``, or the one gate no gate takes as an
        input; refused if the gates form a loop."""
        state: Dict[Hashable, int] = {}
        path: list = []

        def visit(g) -> None:
            state[g] = 1
            path.append(g)
            for x in gates[g][-1]:
                if x not in gates:
                    continue
                if state.get(x) == 1:
                    loop = path[path.index(x) :] + [x]
                    raise ValueError(
                        "The gates form a loop, "
                        f"{' -> '.join(map(str, loop))}: a fault tree's "
                        "gates must not; correct the document."
                    )
                if x not in state:
                    visit(x)
            path.pop()
            state[g] = 2

        for g in gates:
            if g not in state:
                visit(g)
        if top is not None:
            if top not in gates:
                raise ValueError(
                    f"top={top!r} is not a gate of fault tree "
                    f"{self.name!r}."
                )
            return top
        inputs = {x for spec in gates.values() for x in spec[-1]}
        roots = [g for g in gates if g not in inputs]
        if len(roots) != 1:
            raise ValueError(
                f"Fault tree {self.name!r} has {len(roots)} gates that are "
                f"no gate's input, {[str(r) for r in roots]}: name the top "
                "event, top=."
            )
        return roots[0]


def _below(gates: dict, top) -> set:
    seen = set()
    stack = [top]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        if x in gates:
            stack.extend(gates[x][-1])
    return seen


def _unknown_function(*args: float) -> float:  # pragma: no cover
    raise AssertionError("not an MEF function")


def _exponential(rate: float, t: float) -> float:
    return float(-np.expm1(-rate * t))


def _weibull(alpha: float, beta: float, t0: float, t: float) -> float:
    return 0.0 if t <= t0 else float(-np.expm1(-(((t - t0) / alpha) ** beta)))


def _checked_time(mission_time) -> Optional[float]:
    """The mission time to read a document at, or None: a finite time, 0 or
    more."""
    from repyability.utils.checks import number_or_nan

    if mission_time is None:
        return None
    value = number_or_nan(mission_time)
    if not (np.isfinite(value) and value >= 0.0):
        raise ValueError(
            "mission_time must be a finite time, 0 or more, got "
            f"{mission_time!r}."
        )
    return value


def from_open_psa(cls, source, tree, mission_time, top):
    """The ``FaultTree`` of an MEF document (see
    ``FaultTree.from_open_psa``)."""
    if tree is not None and not isinstance(tree, str):
        raise TypeError(f"tree must be a fault tree's name, got {tree!r}.")
    mission_time = _checked_time(mission_time)
    reader = _Reader(_parsed(_document(source)), tree, mission_time)
    gates, events, top, groups, uncertainty = reader.tree(top)
    return cls(
        gates,
        events,
        top=top,
        ccf_groups=groups or None,
        uncertainty=uncertainty or None,
    )
