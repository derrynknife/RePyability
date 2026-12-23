"""Components at one of several levels, in a fault tree: its level gates.

A pump may give all of its flow, 60% of it or none: it is at one of three
levels, which exclude each other. A gate ``("level", 60, ["pump"])`` occurs
while the pump is at 60 or worse (a lower level), so that one part of the
tree can ask whether it has failed and another whether it has worn.

What a tree asks of one component are not independent events: a pump that
has failed is at 60 or worse too. Let ``c_1 > c_2 > ... > c_r`` be the
levels a tree asks about, and ``q_k`` the probability that the component is
at ``c_k`` or worse. That event is written as the AND of ``k`` *steps*: the
first, that the component is at ``c_1`` or worse, and each next that it is
at ``c_j`` or worse given that it is at ``c_(j-1)`` or worse, of probability
``q_j / q_(j-1)``. A step says nothing until those before it have occurred,
so it can be taken to be independent of everything else, and the tree over
the steps is an ordinary tree of independent events, some of them repeated:
the exact engine's decision diagram over the steps is the one that decides
the component's level. ``Stepped`` stands in for that structure where
``FaultTree`` evaluates it, and is asked in the levels' own probabilities.

The model of each event is the component's own at that level
(``at_or_worse``): a Markov component's chain with the states at the level or
below as its failed ones; for a component that wears through stages, a life
that ends as the first stage at the level or below begins, and a repair that
lasts the rest of the stages and the component's own repair.
"""

import math
from typing import (
    Any,
    Dict,
    Hashable,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd.capacity import tidy
from repyability.rbd.degrading_node import DegradingNode
from repyability.rbd.markov_node import MarkovComponent
from repyability.rbd.standby_node import StandbyModel
from repyability.utils.checks import is_number

#: An event "the component is at this level or worse", as the tree names it:
#: ``(component, level)``.
Leaf = Tuple[Hashable, float]
#: Every event's probability of not having occurred, or of having.
Chances = Mapping[Hashable, Any]
#: Both, with one event held not to have occurred, and with it held to have.
Held = Tuple[
    Tuple[Dict[Hashable, Any], Dict[Hashable, Any]],
    Tuple[Dict[Hashable, Any], Dict[Hashable, Any]],
]


def is_distribution(model) -> bool:
    """Whether an event's model is the probability of each level its
    component can be at, ``{level: probability}`` (a component's spec is a
    dict too, by names)."""
    return (
        isinstance(model, Mapping)
        and bool(model)
        and all(is_number(level) for level in model)
    )


def checked_distribution(name: Hashable, model: Mapping) -> Dict[float, float]:
    """The probability of each level of the event ``name``'s component,
    checked: levels of at least 0, the highest first, and probabilities that
    add up to 1."""
    out: Dict[float, float] = {}
    for level, chance in model.items():
        if not float(level) >= 0.0:
            raise ValueError(
                f"Event {name!r}: a level must be 0 (failed) or more, got "
                f"{level!r}."
            )
        if not is_number(chance) or not 0.0 <= float(chance) <= 1.0:
            raise ValueError(
                f"Event {name!r}: the probability of level {level!r} must be "
                f"a number in [0, 1], got {chance!r}."
            )
        out[float(level)] = float(chance)
    total = math.fsum(out.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            f"Event {name!r}: the probabilities of its levels must add up to "
            f"1 (they are all the levels it can be at), got {total!r}."
        )
    return {level: out[level] / total for level in sorted(out, reverse=True)}


def levels_of(name: Hashable, model) -> Tuple[float, ...]:
    """The levels the component of the event ``name`` can be at, the highest
    first and 0, failed, last."""
    life = life_of(model)
    if is_distribution(model):
        given: Any = model
    elif isinstance(life, DegradingNode):
        given = life.capacities
    elif isinstance(model, MarkovComponent) and model.capacity is not None:
        given = model.capacity.values()
    else:
        raise ValueError(
            f"Event {name!r} has no levels for a level gate to ask about: "
            "give it as a DegradingNode (the capacity of each stage it wears "
            "through; as the 'reliability' of a component spec, if it is "
            "repaired), as a MarkovComponent with a capacity for each state, "
            "or as the probability of each level, {level: probability}."
        )
    return tuple(sorted({0.0, *map(tidy, map(float, given))}, reverse=True))


def life_of(model) -> Any:
    """An event's life: its spec's, or the model itself."""
    if isinstance(model, dict) and not is_distribution(model):
        return model.get("reliability")
    return model


def at_or_worse(name: Hashable, model, level: float) -> Any:
    """The model, as a tree takes an event's, of the component of the event
    ``name`` being at ``level`` or worse."""
    if is_distribution(model):
        return math.fsum(p for at, p in model.items() if tidy(at) <= level)
    if isinstance(model, MarkovComponent):
        return _chain_at(model, level)
    life = life_of(model)
    if model is not life and model.get("inspection") is not None:
        raise NotImplementedError(
            f"Event {name!r}: with an 'inspection' its failures are found by "
            "tests, and what a test finds of a worn component is not "
            "modelled, so level gates do not take one. Leave the inspection "
            "out, for a failure found at once, or ask about a component that "
            "has none."
        )
    above = [tidy(capacity) > level for capacity in life.capacities]
    first = sum(above)
    if not all(above[:first]):
        raise NotImplementedError(
            f"Event {name!r}: the capacities of its stages, "
            f"{list(life.capacities)}, rise above {level:g} again after they "
            "have fallen to it, so it does not reach that level once in a "
            "life. Give it as a MarkovComponent, with a capacity for each "
            "state."
        )
    stages = life.reliabilities
    if first == len(stages):
        return model
    before = _in_turn(stages[:first])
    if model is life:
        return before
    repair = model["repairability"]
    after = stages[first:] + (
        [] if isinstance(repair, str) else [repair]  # "instant" takes no time
    )
    return {**model, "reliability": before, "repairability": _in_turn(after)}


def _in_turn(times: Sequence[Any]) -> Any:
    """The time that independent ``times`` take one after another."""
    return times[0] if len(times) == 1 else StandbyModel(list(times))


def _chain_at(component: MarkovComponent, level: float) -> MarkovComponent:
    """The Markov component, failed in its states at ``level`` or below. A
    component that is not restored from its failed states stays in the one it
    fails into: they are one state here, as no level tells them apart."""
    assert component.capacity is not None
    above = [s for s in component.up if tidy(component.capacity[s]) > level]
    if len(above) == len(component.up):
        return component
    end = {state: state for state in component.states}
    if not component.repairable:
        failed = [s for s in component.states if s not in component.up]
        end.update(dict.fromkeys(failed, failed[0]))
    rates: Dict[tuple, float] = {}
    for (source, target), rate in component.rates.items():
        if source in component.up or component.repairable:
            move = (source, end[target])
            rates[move] = rates.get(move, 0.0) + rate
    start: Dict[Hashable, float] = {}
    for state, chance in component.start.items():
        start[end[state]] = start.get(end[state], 0.0) + chance
    return MarkovComponent(
        list(dict.fromkeys(end.values())),
        rates,
        up=above,
        start=start,
    )


class _SpecAt(NamedTuple):
    """What a parameter's sensitivity moves (a ``_model_utils.lever_spec``)
    in the model of a component being at ``level`` or worse: the
    parameters of the component's own ``spec``."""

    name: Hashable
    spec: Any
    level: float

    @property
    def params(self) -> list:
        """The parameters' values."""
        return self.spec.params

    def build(self, values) -> Any:
        """The model with the parameters at ``values``."""
        return at_or_worse(self.name, self.spec.build(values), self.level)


class Levels:
    """What a tree's level gates ask of its components: for each component
    asked about, its ``leaves``, the events "at this level or worse", from
    the highest level to the lowest. A tree without level gates has none,
    and its events are then each their own.

    ``models`` are the models of the tree's two-state events: the leaves'
    and the other events'. ``better`` is the probability that a component
    given by its levels' probabilities is above each of its leaves' levels
    (above 0, if no level gate asks about it), the sum of those levels' own,
    so that a small one keeps its digits."""

    def __init__(
        self,
        leaves: Mapping[Hashable, Tuple[Leaf, ...]],
        events: Mapping[Hashable, Any],
    ):
        self.leaves = dict(leaves)
        self._place: Dict[Hashable, Tuple[Tuple[Hashable, ...], int]] = {
            leaf: (own, k)
            for own in self.leaves.values()
            for k, leaf in enumerate(own)
        }
        self.models: Dict[Hashable, Any] = {}
        self.better: Dict[Hashable, float] = {}
        for name, model in events.items():
            asked: Dict[Hashable, float] = {name: 0.0}
            if name in self.leaves:
                asked = {leaf: leaf[1] for leaf in self.leaves[name]}
            elif not is_distribution(model):
                self.models[name] = model
                continue
            for leaf, level in asked.items():
                self.models[leaf] = at_or_worse(name, model, level)
                if is_distribution(model):
                    self.better[leaf] = math.fsum(
                        p for at, p in model.items() if tidy(at) > level
                    )

    def __bool__(self) -> bool:
        return bool(self.leaves)

    def _of(self, event: Hashable) -> Tuple[Tuple[Hashable, ...], int]:
        """The events of the component of ``event``, the best level's first,
        and the place of ``event`` among them: a two-state event is alone."""
        return self._place.get(event, ((event,), 0))

    def specs(self, event: Hashable, spec: Any) -> Dict[Hashable, Any]:
        """What moves the parameters of ``spec``, the model's of ``event``,
        in each two-state event that the tree has in its place."""
        return {
            leaf: _SpecAt(event, spec, leaf[1])
            for leaf in self.leaves.get(event, ())
        } or {event: spec}

    def even(self, events) -> Dict[Hashable, np.ndarray]:
        """The probability of each of the ``events`` with every state that
        the tree tells apart as likely as the others: a half, or for a
        component's ``k``-th of ``r`` leaves, the ``r + 1 - k`` states it
        covers of ``r + 1``."""
        out = {}
        for event in events:
            own, k = self._of(event)
            out[event] = np.full(1, (len(own) - k) / (len(own) + 1))
        return out

    def given(self, p: Chances, q: Chances, event: Hashable) -> Held:
        """The events' probabilities ``(p, q)`` given that ``event`` has not
        occurred, and given that it has. A component known to be better than
        a level, or at it or worse, is at the levels it may still be at in
        proportion to their probabilities."""
        own, k = self._of(event)
        better, worse = (dict(p), dict(q)), (dict(p), dict(q))
        ones, zeros = np.ones(np.shape(q[event])), np.zeros(np.shape(q[event]))
        for m, leaf in enumerate(own):
            if m <= k:
                worse[0][leaf], worse[1][leaf] = zeros, ones
            else:
                worse[0][leaf], worse[1][leaf] = _share(
                    _between(p, q, event, leaf), q[leaf], q[event], (1.0, 0.0)
                )
            if m >= k:
                better[0][leaf], better[1][leaf] = ones, zeros
            else:
                better[0][leaf], better[1][leaf] = _share(
                    p[leaf], _between(p, q, leaf, event), p[event], (0.0, 1.0)
                )
        return better, worse

    def beside(self, p: Chances, q: Chances, event: Hashable) -> Held:
        """The events' probabilities ``(p, q)`` with ``event`` just not
        occurred, and with it just occurred: a component one step better
        than the event's level, and exactly at it."""
        own, k = self._of(event)
        better, worse = (dict(p), dict(q)), (dict(p), dict(q))
        ones, zeros = np.ones(np.shape(q[event])), np.zeros(np.shape(q[event]))
        for m, leaf in enumerate(own):
            for held, occurred in ((better, m < k), (worse, m <= k)):
                held[0][leaf] = zeros if occurred else ones
                held[1][leaf] = ones if occurred else zeros
        return better, worse

    def potentials(
        self, own: Chances, waits: Chances, p: Chances, q: Chances
    ) -> dict:
        """How far the top event's probability falls if each event is known
        not to occur: ``own``, its derivative (in ``waits``) times the
        event's probability; and for a component's level, what its other
        levels' probabilities, in which it is linear too, fall by: a worse
        one's all of itself, and a better one ``m``'s ``q p_m / p``."""
        out = dict(own)
        for leaves in self.leaves.values():
            for k, event in enumerate(leaves):
                for worse in leaves[k + 1 :]:  # noqa: E203
                    out[event] = out[event] + own[worse]
                for better in leaves[:k]:
                    kept, _ = _share(p[better], 0.0, p[event], (0.0, 1.0))
                    out[event] = out[event] + waits[better] * q[event] * kept
        return out

    def within(self, events) -> list:
        """The ``events``, and with a component's level the better ones it
        is at or worse than too."""
        out: list = []
        for event in events:
            own, k = self._of(event)
            out += own[: k + 1]
        return out

    def names(self, unknown) -> str:
        """For a message on the ``unknown`` events: how the tree names those
        of them that are components its level gates ask about."""
        asked = [leaf for e in unknown for leaf in self.leaves.get(e, ())]
        if not asked:
            return ""
        return (
            " A component that level gates ask about is named with the level "
            f"it is at, or worse than: {', '.join(map(str, asked))}."
        )

    def steps(self, p: Chances, q: Optional[Chances]) -> Tuple[dict, dict]:
        """The probabilities of the events and the steps of not having
        occurred and of having, from the events' and the leaves'."""
        p = dict(p)
        q = {e: 1.0 - np.asarray(v) for e, v in p.items()} if q is None else q
        works, fails = dict(p), dict(q)
        for own in self.leaves.values():
            for better, leaf in zip(own, own[1:]):
                works[leaf], fails[leaf] = _share(
                    _between(p, q, better, leaf),
                    q[leaf],
                    q[better],
                    (1.0, 0.0),
                )
        return works, fails

    def deepest(self, steps) -> frozenset:
        """A cut set over the steps, over the events: of a component's
        steps, those to its worst level in the set stand for that level."""
        out = set(steps)
        for own in self.leaves.values():
            out.difference_update(
                [a for a, b in zip(own, own[1:]) if b in out]
            )
        return frozenset(out)


def _between(p: Chances, q: Chances, better: Hashable, worse: Hashable) -> Any:
    """The probability of having come to the level of the leaf ``better`` or
    worse but not to that of ``worse``: the difference of whichever of the
    two sides' probabilities are the smaller."""
    p_better, p_worse = np.asarray(p[better]), np.asarray(p[worse])
    q_better, q_worse = np.asarray(q[better]), np.asarray(q[worse])
    return np.maximum(
        np.where(q_better <= p_worse, q_better - q_worse, p_worse - p_better),
        0.0,
    )


def _share(works, fails, whole, unsure: Tuple[float, float]) -> tuple:
    """The two parts ``works`` and ``fails`` of a probability as shares of
    the ``whole``; ``unsure`` where it is 0, so that nothing follows from
    them."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return tuple(
            np.where(np.asarray(whole) > 0.0, np.minimum(part / whole, 1.0), c)
            for part, c in zip((works, fails), unsure)
        )


class Stepped:
    """The exact engine's ``structure`` over a tree's steps (see the module's
    docstring), asked in the probabilities of its events and of its
    ``levels``' leaves: it stands in for a ``modular.Decomposition`` (or a
    ``_ft_logic.NonCoherent``) wherever the tree is evaluated."""

    flow = None
    root = None
    terms = ()

    def __init__(self, structure, levels: Levels):
        self._structure, self._levels = structure, levels

    def probabilities(self, p, q=None, **options) -> tuple:
        """The probabilities that the top event has not occurred and that it
        has."""
        return self._structure.probabilities(
            *self._levels.steps(p, q), **options
        )

    def value_and_gradient(self, p, q, shape=None) -> tuple:
        """Those of ``probabilities``, and by event how fast the first rises
        with the probability that it has not occurred. For a component's
        level, that is with the others' probabilities as they are: by how
        much the system is likelier to work with the component one of the
        tree's levels better than with it exactly there (Griffith, 1980).
        That is the derivative by the step to the level, those before it
        taken and the next one not."""
        p, q = self._levels.steps(p, q)
        works, fails, gradient = self._structure.value_and_gradient(
            p, q, shape=shape
        )
        for own in self._levels.leaves.values():
            if len(own) == 1:
                continue
            for leaf in own:
                at, _ = self._levels.beside(p, q, leaf)
                _, _, found = self._structure.value_and_gradient(
                    *at, shape=shape
                )
                gradient[leaf] = found.get(leaf, 0.0)
        return works, fails, gradient

    def failed_cut_sets(self, p, q, shape=None) -> dict:
        """The probability that some minimal cut set that holds each event
        has occurred: for a component's level, one that holds it or a worse
        one of the component's."""
        return self._structure.failed_cut_sets(
            *self._levels.steps(p, q), shape=shape
        )

    def cut_sets(self, max_order: Optional[int] = None) -> set:
        """The minimal cut sets, a component in one at the best level that
        is bad enough."""
        most = max(map(len, self._levels.leaves.values()))
        found = map(
            self._levels.deepest,
            self._structure.cut_sets(
                None if max_order is None else max_order * most
            ),
        )
        return {s for s in found if max_order is None or len(s) <= max_order}

    def works(self, status: Mapping[Hashable, bool]) -> bool:
        """Whether the top event does not occur with each event as
        ``status`` says (true for one that has not occurred): at a level, a
        component is at every better one or worse too."""
        status = dict(status)
        for own in self._levels.leaves.values():
            for better, leaf in reversed(list(zip(own, own[1:]))):
                status[better] = status[better] and status[leaf]
        return self._structure.works(status)
