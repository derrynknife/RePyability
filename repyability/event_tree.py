"""Event trees: an initiating event's frequency through its barriers to the
frequency of each outcome.

An event tree starts from an *initiating event*, which occurs at a
frequency, and asks, heading by heading, whether each barrier (a safety
function, a protection layer, an operator action) works or fails on the
demand. A *sequence* is one path through the headings: each heading
succeeded, failed or was not asked (a heading a path does not reach). Its
frequency is the initiator's times the probability of the path, and an
*outcome* collects the sequences that end the same way (NASA's *PRA
Procedures Guide*, IEC 62502, LOPA in IEC 61511-3).

A heading is a fault tree (its top event, the barrier failing) or a
probability (an independent protection layer). The trees may share basic
events (a support system several barriers need), so the headings are not
independent and the probability of a path is not the product of its
branches'. Here it is exact: each sequence is written as one fault tree,
its top the AND of each asked heading's top event or its NOT, over the
headings' gates (named apart by heading) and their events (an event of
one name the same event in every heading), and evaluated by the
non-coherent tree's decision diagram (``_ft_logic.py``). No value is
worked out here: each comes from ``FaultTree``.
"""

import dataclasses
import itertools
import json
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Hashable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
from numpy.typing import ArrayLike

from repyability.fault_tree import FaultTree
from repyability.rbd import _measures
from repyability.rbd._importances import with_importances
from repyability.rbd.capacity import is_distribution
from repyability.rbd.routes import AnalysisRoute, AnalysisRoutes, Refused
from repyability.utils.checks import is_number, is_whole, one_of, real_array
from repyability.utils.deprecation import refuse_removed_names
from repyability.utils.json_io import read_json, write_json
from repyability.utils.own_models import owns_models

if TYPE_CHECKING:  # pragma: no cover
    from repyability.rbd.results import (
        ConfidenceInterval,
        ExceedanceFrequencies,
        ExpectedConsequence,
        ImportanceTable,
        Lever,
        OutcomeFrequencies,
        SequenceFrequencies,
        SequenceProbabilities,
        TornadoResult,
    )

#: A heading's branches on a path: it succeeded, it failed, or the path
#: does not ask it (None).
BRANCHES = ("success", "failure", None)

#: The approximations ``sequence_probabilities`` and the rest take, besides
#: the exact values (None).
APPROXIMATIONS = ("rare_event", "independent")

#: The version of a saved event tree (``to_dict``), and the last one read. A
#: tree with consequences or an uncertainty of its own, which an earlier
#: release would pass over, is saved as ``LATEST``; any other as it always
#: was, which is ``VERSION``, with no version written.
VERSION = 1
LATEST = 2


@dataclasses.dataclass(frozen=True)
class _Gate:
    """A gate a sequence's tree adds: the sequence's top (``heading``
    None), or the NOT of a heading's top event."""

    heading: Hashable = None


Path = Tuple[Optional[str], ...]


@owns_models
@refuse_removed_names
class EventTree:
    """An event tree: an initiating event's frequency through the success
    or failure of each heading to the frequency of each outcome, exactly,
    headings that share basic events included.

    See the guide's [event trees](../guide/event-trees.md).

    Parameters
    ----------
    initiator : float or FaultTree
        The initiating event's frequency, a number 0 or more (per unit
        time), or a [`FaultTree`][repyability.FaultTree] of repaired events
        whose long-run frequency of its top event,
        [`system_failure_frequency`][repyability.FaultTree.system_failure_frequency],
        is the initiator's. The headings are taken as probabilities on
        demand given that it has occurred: an initiator tree's events are
        not shared with them.
    headings : list of (name, FaultTree or float)
        The headings in the order they are asked, each a name and either a
        ``FaultTree``, whose top event is the heading failing, or the
        probability that it fails (an independent protection layer, which
        stands as a basic event named for the heading). A dict keeps its
        order too. Events of one name in several trees are one event, and
        must have one model; the trees' gates are named apart, as
        ``(heading, gate)``. A tree with dynamic gates or common-cause
        groups is refused (write a shared cause as a shared event).
    sequences : dict, optional
        ``{path: outcome}``: each path a tuple with an entry per heading,
        ``"success"``, ``"failure"`` or None (the path does not ask the
        heading), and its outcome any name. The paths must partition the
        initiator: every combination of the headings' successes and
        failures on exactly one path. By default every combination is a
        path of its own, its outcome the path, in the usual order (every
        heading succeeding first, the last heading's branch changing
        fastest).
    consequences : dict, optional
        ``{outcome: consequence}``: what each outcome costs when it comes
        about, a number 0 or more (fatalities, money, tonnes released), or
        several by name, ``{outcome: {name: number}}``. An outcome left out
        costs nothing. ``expected_consequence`` and
        ``exceedance_frequencies`` work from them.
    uncertainty : dict, optional
        What is known of the uncertainty of the tree's own numbers (keyword
        only), as
        [`outcome_frequencies_uncertainty`][repyability.EventTree.outcome_frequencies_uncertainty]
        takes it: ``{event: {parameter name: distribution}}``, ``"p"`` the
        parameter of a heading given as a probability, and ``{None:
        {"frequency": distribution}}`` for the initiating event; events that
        share one number go together in a tuple. The tree carries it, as a
        ``FaultTree`` carries its own: this, and what its headings' trees
        carry for the other events, is what the ``*_uncertainty`` methods
        draw unless they are given another. It is saved with the tree,
        written to Open-PSA and read from it. An event of several headings
        is drawn once: where their trees give it different uncertainties, it
        takes the one given here. By default none.

    Attributes
    ----------
    initiator : float or FaultTree
        As given (a number as a float).
    frequency : float
        The initiator's frequency.
    headings : dict
        ``{name: FaultTree or float}``, in order.
    sequences : dict
        ``{path: outcome}``, in order.
    consequences : dict
        ``{outcome: consequence}``, as given (empty for none).
    uncertainty : dict
        The uncertainty the event tree was given (empty for none); its
        headings' trees carry their own.
    events : dict
        ``{event: model}``: every heading tree's events, and each
        probability heading as an event of its name.
    shared_events : frozenset
        The events of more than one heading: what makes the headings
        dependent.

    Raises
    ------
    ValueError
        If the initiator is not a frequency or a tree, a heading is not
        named once or its model is neither a tree nor a probability in [0,
        1], an event has different models in two headings, a probability
        heading is named as an event, the paths are malformed or do not
        partition the initiator (naming a combination on none or on two),
        a consequence is not a number 0 or more, or of no outcome, an
        uncertainty cannot be drawn, or two headings' trees carry different
        ones of one event.
    NotImplementedError
        For a heading tree with dynamic gates or common-cause groups, an
        FDEP gate forcing an event another heading has, or an uncertainty
        given for an initiating event that is a fault tree (which carries
        its own).

    Examples
    --------
    A loss of cooling (0.1 a year) calls on injection and then on
    recirculation; both pumps need the one power supply:

    >>> from repyability import EventTree, FaultTree
    >>> injection = FaultTree(
    ...     {"no injection": ("or", ["pump A", "power"])},
    ...     {"pump A": 0.05, "power": 0.01},
    ... )
    >>> recirculation = FaultTree(
    ...     {"no recirculation": ("or", ["pump B", "power"])},
    ...     {"pump B": 0.1, "power": 0.01},
    ... )
    >>> tree = EventTree(
    ...     0.1, [("injection", injection), ("recirculation", recirculation)]
    ... )
    >>> frequencies = tree.sequence_frequencies().frequencies
    >>> round(frequencies["failure", "failure"], 8)  # 0.1 * P(both fail)
    0.001495
    >>> naive = tree.sequence_frequencies(approximation="independent")
    >>> round(naive.frequencies["failure", "failure"], 8)  # 0.1 * .0595 * .109
    0.00064855
    """

    def __init__(
        self,
        initiator: Any,
        headings: Any,
        sequences: Optional[Mapping[Sequence, Hashable]] = None,
        consequences: Optional[Mapping[Hashable, Any]] = None,
        *,
        uncertainty: Optional[Mapping[Hashable, Any]] = None,
    ):
        from repyability import _et_uncertainty

        self.initiator, self.frequency = _initiator(initiator)
        self.headings = _headings(headings)
        self._merge()
        self.uncertainty = _et_uncertainty.taken(self, uncertainty)
        self.sequences = _sequences(list(self.headings), sequences)
        self.consequences = _consequences(
            list(dict.fromkeys(self.sequences.values())), consequences
        )
        self._trees: Dict[Tuple[Path, Optional[str]], Optional[FaultTree]]
        self._trees = {}
        for path in self.sequences:
            self._trees[path, None] = self._tree(path, rare_event=False)

    # -- building --------------------------------------------------------

    def _merge(self) -> None:
        """The headings' events as one set, each event one model; the
        gates of each tree named apart by heading."""
        events: Dict[Hashable, Any] = {}
        owner: Dict[Hashable, Hashable] = {}
        holders: Dict[Hashable, set] = {}
        gates: Dict[Hashable, Dict[Hashable, tuple]] = {}
        tops: Dict[Hashable, Hashable] = {}
        for heading, model in self.headings.items():
            if not isinstance(model, FaultTree):
                continue
            for event, event_model in model.events.items():
                holders.setdefault(event, set()).add(heading)
                if event in events:
                    if not _same(events[event], event_model):
                        raise ValueError(
                            f"Event {event!r} has different models in "
                            f"headings {owner[event]!r} and {heading!r}: an "
                            "event of one name is one event in every "
                            "heading, so give it one model there (or name "
                            "the two events apart)."
                        )
                    continue
                events[event], owner[event] = event_model, heading
            gates[heading] = _named_apart(heading, model)
            tops[heading] = (heading, model.top)
        for heading, model in self.headings.items():
            if isinstance(model, FaultTree):
                continue
            if heading in events:
                raise ValueError(
                    f"Heading {heading!r} is a probability, which stands as "
                    f"a basic event of its name, and {heading!r} is also an "
                    f"event of heading {owner[heading]!r}: rename the "
                    "heading."
                )
            events[heading] = model
            holders[heading] = {heading}
            tops[heading] = heading
        self._forced_apart(holders)
        if None in events:
            raise ValueError(
                "An event may not be named None, which names the initiating "
                "event (its frequency is the lever (None, 'frequency')): "
                "rename it."
            )
        self.events = events
        #: Every event under one gate: a fault tree whose events are the
        #: event tree's, for what is asked of the events themselves, and
        #: which carries their uncertainty.
        self._pool = FaultTree(
            {_Gate(): ("or", list(events))}, events, top=_Gate()
        )
        self.shared_events = frozenset(
            e for e, held in holders.items() if len(held) > 1
        )
        self._gates, self._tops = gates, tops

    def _forced_apart(self, holders: Dict[Hashable, set]) -> None:
        """Raise if an FDEP gate forces an event another heading has: in a
        sequence's tree it would force it there too, which that heading's
        own tree does not."""
        for heading, model in self.headings.items():
            if not isinstance(model, FaultTree):
                continue
            for gate, spec in model.gates.items():
                if spec[0] != "fdep":
                    continue
                shared = sorted(
                    str(e) for e in spec[2] if len(holders.get(e, ())) > 1
                )
                if shared:
                    raise NotImplementedError(
                        f"FDEP gate {gate!r} of heading {heading!r} forces "
                        f"event(s) {shared}, which another heading has "
                        "too: a sequence would force them there as well. "
                        "Write the dependency as an OR gate of the event "
                        "and its trigger in each heading that has it."
                    )

    def _tree(self, path: Path, rare_event: bool) -> Optional[FaultTree]:
        """The fault tree of a path: its top the AND of each asked
        heading's top event (failure) or its NOT (success; left out with
        ``rare_event``), over the asked headings' gates and events. None
        for a path asking nothing (its probability is 1)."""
        gates: Dict[Hashable, tuple] = {}
        events: Dict[Hashable, Any] = {}
        inputs: List[Hashable] = []
        for heading, branch in zip(self.headings, path):
            if branch is None or (rare_event and branch == "success"):
                continue
            model = self.headings[heading]
            if isinstance(model, FaultTree):
                gates.update(self._gates[heading])
                events.update({e: self.events[e] for e in model.events})
            else:
                events[heading] = model
            top = self._tops[heading]
            if branch == "failure":
                inputs.append(top)
            else:
                gates[_Gate(heading)] = ("not", [top])
                inputs.append(_Gate(heading))
        if not inputs:
            return None
        gates[_Gate()] = ("and", inputs)
        return FaultTree(gates, events, top=_Gate())

    def sequence_tree(
        self, path: Sequence, approximation: Optional[str] = None
    ) -> Optional[FaultTree]:
        """The fault tree of one sequence: its top event the AND of each
        asked heading's top event (where the path fails it) or its NOT
        (where the path succeeds), over the headings' gates, named
        ``(heading, gate)``, and their events, one event to a name.

        Its ``top_event_probability`` is the sequence's probability, its
        [`prime_implicants`][repyability.FaultTree.prime_implicants] the
        sequence's smallest combinations of events occurring and not
        occurring (its minimal cut sets, where it only fails headings).

        Parameters
        ----------
        path : tuple
            One of the tree's paths (see ``sequences``).
        approximation : str, optional
            None (the default) for the sequence as it is, or
            ``"rare_event"`` for the tree with the headings the path
            succeeds left out, which the rare-event values evaluate.

        Returns
        -------
        FaultTree or None
            The tree; None for a path that asks no heading (with
            ``"rare_event"``, one that fails none), whose probability is 1.

        Raises
        ------
        ValueError
            If ``path`` is not one of the tree's paths, or
            ``approximation`` is not None or ``"rare_event"``.

        Examples
        --------
        >>> from repyability import EventTree, FaultTree
        >>> barrier = FaultTree(
        ...     {"fails": ("or", ["valve", "power"])},
        ...     {"valve": 0.05, "power": 0.01},
        ... )
        >>> tree = EventTree(0.1, [("relief", barrier), ("operator", 0.1)])
        >>> sequence = tree.sequence_tree(("success", "failure"))
        >>> round(sequence.top_event_probability(), 6)  # 0.95 * 0.99 * 0.1
        0.09405
        """
        if approximation is not None:
            one_of("approximation", approximation, ("rare_event",))
        path = self._path(path)
        return self._sequence_tree(path, approximation)

    def _sequence_tree(
        self, path: Path, approximation: Optional[str]
    ) -> Optional[FaultTree]:
        key = (path, approximation)
        if key not in self._trees:
            self._trees[key] = self._tree(
                path, rare_event=approximation == "rare_event"
            )
        return self._trees[key]

    def _path(self, path: Sequence) -> Path:
        """``path`` as one of the tree's paths, or a ValueError."""
        try:
            key = tuple(path)
        except TypeError:
            key = None
        if key not in self.sequences:
            raise ValueError(
                f"{path!r} is not one of the event tree's paths: give a "
                "tuple of 'success', 'failure' or None per heading, as "
                "sequences lists them."
            )
        return key  # type: ignore[return-value]

    # -- the events ------------------------------------------------------

    def _event_model(self, event: Hashable) -> Any:
        """An event's model, a probability's as a fault tree draws it (see
        ``FaultTree._event_model``)."""
        return self._pool._event_model(event)

    def _failing(self, t) -> Dict[Hashable, np.ndarray]:
        """Each event's probability of having occurred at ``t``, in the
        shape of ``t``."""
        times, shape = self._pool._times(t)
        _, q = self._pool._event_probabilities(times)
        return {event: row.reshape(shape) for event, row in q.items()}

    # -- rebuilding ------------------------------------------------------

    @property
    def _init_args(self) -> dict:
        """The constructor's arguments for this event tree."""
        return {
            "initiator": self.initiator,
            "headings": dict(self.headings),
            "sequences": dict(self.sequences),
            "consequences": dict(self.consequences) or None,
            "uncertainty": dict(self.uncertainty),
        }

    @property
    def _has_own_frequency(self) -> bool:
        """Whether the initiating event's frequency is a number, rather
        than a fault tree's."""
        return not isinstance(self.initiator, FaultTree)

    def _moved(self, event: Hashable, to: Any) -> dict:
        """The constructor's arguments for this event tree with another
        model for ``event``, in every heading that has it (one given as a
        probability staying one), or, for None, another frequency for the
        initiating event. The moved number's uncertainty, which was about
        where it was, is left out."""
        from repyability.rbd.uncertainty import without

        args = self._init_args
        args["uncertainty"] = without(self.uncertainty, {event}, self.events)
        if event is None:
            return {**args, "initiator": to}
        given = self._pool._as_event(event, to)
        for name, heading in self.headings.items():
            if not isinstance(heading, FaultTree):
                args["headings"][name] = given if name == event else heading
            elif event in heading.events:
                own = heading._init_args
                own["events"][event] = given
                args["headings"][name] = FaultTree(
                    **own,
                    uncertainty=without(
                        heading.uncertainty, {event}, heading.events
                    ),
                )
        return args

    # -- values ----------------------------------------------------------

    def _times(self, t) -> Tuple[Optional[np.ndarray], tuple]:
        """``t`` checked, and its shape (``()`` for a number or None)."""
        if t is None:
            return None, ()
        times = real_array(t, "t")
        return times, times.shape

    def _probability(
        self, path: Path, t, shape: tuple, approximation: Optional[str]
    ):
        """A path's probability at ``t``: exactly, with the headings it
        succeeds taken as certain (``"rare_event"``), or as the product
        of its branches' own probabilities (``"independent"``)."""
        if approximation == "independent":
            value: Any = np.ones(shape)
            for heading, branch in zip(self.headings, path):
                if branch is None:
                    continue
                q = self._heading_probability(heading, t, shape)
                value = value * (q if branch == "failure" else 1.0 - q)
            return value
        tree = self._sequence_tree(path, approximation)
        if tree is None:
            return np.ones(shape)
        return np.asarray(tree.top_event_probability(t), dtype=float)

    def _heading_probability(self, heading: Hashable, t, shape: tuple):
        model = self.headings[heading]
        if isinstance(model, FaultTree):
            return np.asarray(model.top_event_probability(t), dtype=float)
        return np.full(shape, model)

    def _values(self, t, approximation: Optional[str]) -> Dict[Path, Any]:
        if approximation is not None:
            one_of("approximation", approximation, APPROXIMATIONS)
        times, shape = self._times(t)
        out = {}
        for path in self.sequences:
            value = self._probability(path, times, shape, approximation)
            out[path] = float(value) if shape == () else value.reshape(shape)
        return out

    def sequence_probabilities(
        self,
        t: Optional[ArrayLike] = None,
        approximation: Optional[str] = None,
    ) -> "SequenceProbabilities":
        """Each sequence's probability given the initiating event: the
        probability that its headings fail and succeed as the path says.

        Exact by default: each sequence's tree (``sequence_tree``) by its
        decision diagram, so a basic event two headings share is one event
        and the sequences' probabilities sum to 1.

        Parameters
        ----------
        t : array_like, optional
            Time/s, a number or an array, at which the headings' events are
            taken (their probabilities of having occurred by ``t``, or of
            being down at ``t`` for repaired events). May be left out when
            no event's probability depends on time.
        approximation : str, optional
            None (the default) for the exact values; ``"rare_event"`` to
            leave out the headings each path succeeds (the probability that
            the failed ones fail together, as many tools quantify a
            sequence: it overstates each, and the sequences then sum to
            more than 1); ``"independent"`` for the product of each
            branch's own probability (its heading's alone), which is wrong
            where headings share events.

        Returns
        -------
        SequenceProbabilities
            [`SequenceProbabilities`][repyability.SequenceProbabilities]:
            ``probabilities`` and ``outcomes`` by path, floats for a number
            ``t`` and arrays for an array.

        Raises
        ------
        ValueError
            If ``t`` is left out and an event's probability depends on
            time, or ``approximation`` is unknown.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> p = tree.sequence_probabilities().probabilities
        >>> round(p["failure", "success"], 6)  # 0.1 * 0.99
        0.099
        """
        from repyability.rbd.results import SequenceProbabilities

        return SequenceProbabilities(
            probabilities=self._values(t, approximation),
            outcomes=dict(self.sequences),
            approximation=approximation,
        )

    def sequence_frequencies(
        self,
        t: Optional[ArrayLike] = None,
        approximation: Optional[str] = None,
    ) -> "SequenceFrequencies":
        """Each sequence's frequency: the initiator's frequency times the
        sequence's probability (see ``sequence_probabilities``). Exact, the
        frequencies sum to the initiator's.

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.
        approximation : str, optional
            None (the default), ``"rare_event"`` or ``"independent"``, as
            for ``sequence_probabilities``.

        Returns
        -------
        SequenceFrequencies
            [`SequenceFrequencies`][repyability.SequenceFrequencies]:
            ``frequencies`` and ``outcomes`` by path, and the
            ``initiator_frequency``.

        Raises
        ------
        ValueError
            As ``sequence_probabilities``.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> f = tree.sequence_frequencies().frequencies
        >>> round(f["failure", "failure"], 6)  # 0.5 * 0.1 * 0.01
        0.0005
        """
        from repyability.rbd.results import SequenceFrequencies

        values = self._values(t, approximation)
        return SequenceFrequencies(
            frequencies={
                path: self.frequency * value for path, value in values.items()
            },
            outcomes=dict(self.sequences),
            initiator_frequency=self.frequency,
            approximation=approximation,
        )

    def outcome_frequencies(
        self,
        t: Optional[ArrayLike] = None,
        approximation: Optional[str] = None,
    ) -> "OutcomeFrequencies":
        """Each outcome's frequency: the sum of its sequences' (see
        ``sequence_frequencies``).

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.
        approximation : str, optional
            None (the default), ``"rare_event"`` or ``"independent"``, as
            for ``sequence_probabilities``.

        Returns
        -------
        OutcomeFrequencies
            [`OutcomeFrequencies`][repyability.OutcomeFrequencies]:
            ``frequencies`` and the ``sequences`` of each outcome, in the
            order the outcomes first appear, and the
            ``initiator_frequency``.

        Raises
        ------
        ValueError
            As ``sequence_probabilities``.

        Examples
        --------
        LOPA: an overpressure (0.2 a year) leads to a release unless the
        alarm or the relief valve stops it:

        >>> from repyability import EventTree
        >>> tree = EventTree(
        ...     0.2,
        ...     [("alarm", 0.1), ("relief", 0.01)],
        ...     {
        ...         ("success", None): "safe",
        ...         ("failure", "success"): "safe",
        ...         ("failure", "failure"): "release",
        ...     },
        ... )
        >>> round(tree.outcome_frequencies().frequencies["release"], 6)
        0.0002
        """
        from repyability.rbd.results import OutcomeFrequencies

        values = self._values(t, approximation)
        frequencies: Dict[Hashable, Any] = {}
        sequences: Dict[Hashable, List[Path]] = {}
        for path, outcome in self.sequences.items():
            value = self.frequency * values[path]
            if outcome in frequencies:
                frequencies[outcome] = frequencies[outcome] + value
            else:
                frequencies[outcome] = value
            sequences.setdefault(outcome, []).append(path)
        return OutcomeFrequencies(
            frequencies=frequencies,
            sequences=sequences,
            initiator_frequency=self.frequency,
            approximation=approximation,
        )

    # -- consequences ----------------------------------------------------

    def _require_consequences(self) -> None:
        """Refuse a tree whose outcomes were given no consequences."""
        if not self.consequences:
            raise Refused(
                "The event tree has no consequences: give what each outcome "
                "costs, EventTree(..., consequences={outcome: number}), its "
                "fatalities, money or tonnes released, say."
            )

    def _consequence(
        self, of: Optional[str]
    ) -> Tuple[Optional[str], Dict[Hashable, float]]:
        """The consequence asked for, by its name (None where the outcomes
        have one, unnamed), and every outcome's (0 for one given none)."""
        self._require_consequences()
        given = self.consequences
        if not any(isinstance(cost, dict) for cost in given.values()):
            if of is not None:
                raise ValueError(
                    "of names one of several consequences, and here each "
                    f"outcome has one, with no name: leave of out, got {of!r}."
                )
            costs = given
        else:
            names = tuple(
                dict.fromkeys(name for cost in given.values() for name in cost)
            )
            if of is None and len(names) > 1:
                raise ValueError(
                    "The outcomes have several consequences: give the one "
                    f"wanted, of= one of {list(names)}."
                )
            of = names[0] if of is None else of
            one_of("of", of, names)
            costs = {o: cost.get(of, 0.0) for o, cost in given.items()}
        return of, {
            outcome: costs.get(outcome, 0.0)
            for outcome in dict.fromkeys(self.sequences.values())
        }

    def expected_consequence(
        self, t: Optional[ArrayLike] = None, *, of: Optional[str] = None
    ) -> "ExpectedConsequence":
        """What the initiating event costs on average per unit time (the
        total risk), and each outcome's part of it: the sum over the
        outcomes of each one's frequency times its consequence.

        Exact, from ``outcome_frequencies``.

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.
        of : str, optional
            Which consequence, where the outcomes have several by name.

        Returns
        -------
        ExpectedConsequence
            [`ExpectedConsequence`][repyability.ExpectedConsequence]: the
            ``total``, each outcome's ``contributions`` and ``shares``, and
            the ``frequencies`` and ``consequences`` they come from.

        Raises
        ------
        ValueError
            If the tree has no consequences, ``of`` is not the name of
            one (or is left out where there are several), or ``t`` is left
            out and an event's probability depends on time.

        Examples
        --------
        A gas release, once in 100 years, that may ignite (0.1), with
        people near (0.2) or not:

        >>> from repyability import EventTree
        >>> tree = EventTree(
        ...     0.01,
        ...     [("no ignition", 0.1), ("area clear", 0.2)],
        ...     {
        ...         ("success", None): "dispersed",
        ...         ("failure", "success"): "fire",
        ...         ("failure", "failure"): "fire among people",
        ...     },
        ...     {"fire": 1, "fire among people": 5},
        ... )
        >>> risk = tree.expected_consequence()
        >>> round(risk.total, 6)  # 0.01 * 0.1 * (0.8 * 1 + 0.2 * 5)
        0.0018
        >>> round(risk.shares["fire among people"], 6)  # 1 / 1.8
        0.555556
        """
        from repyability.rbd.results import ExpectedConsequence

        of, costs = self._consequence(of)
        frequencies = self.outcome_frequencies(t).frequencies
        contributions = {
            outcome: frequencies[outcome] * cost
            for outcome, cost in costs.items()
        }
        total = sum(contributions.values())
        shape = np.shape(total)
        with np.errstate(divide="ignore", invalid="ignore"):
            shares = {
                outcome: np.divide(part, total)
                for outcome, part in contributions.items()
            }
        return ExpectedConsequence(
            total=total,
            contributions=contributions,
            shares=self._out(shares, shape),
            consequences=costs,
            frequencies=frequencies,
            of=of,
        )

    def exceedance_frequencies(
        self, t: Optional[ArrayLike] = None, *, of: Optional[str] = None
    ) -> "ExceedanceFrequencies":
        """How often a consequence of N or more comes about, against N: the
        numbers of an F-N curve.

        Exact, from ``outcome_frequencies``: at each consequence the
        outcomes have, the frequencies of the outcomes that cost that much
        or more, added up.

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.
        of : str, optional
            Which consequence, where the outcomes have several by name.

        Returns
        -------
        ExceedanceFrequencies
            [`ExceedanceFrequencies`][repyability.ExceedanceFrequencies]:
            the ``levels``, ascending, the ``frequencies`` of that much or
            more, the ``outcomes`` at each level, and ``at(level)`` for any
            other.

        Raises
        ------
        ValueError
            As ``expected_consequence``.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(
        ...     0.01,
        ...     [("no ignition", 0.1), ("area clear", 0.2)],
        ...     {
        ...         ("success", None): "dispersed",
        ...         ("failure", "success"): "fire",
        ...         ("failure", "failure"): "fire among people",
        ...     },
        ...     {"fire": 1, "fire among people": 5},
        ... )
        >>> curve = tree.exceedance_frequencies()
        >>> for n, f in zip(curve.levels, curve.frequencies):
        ...     print(n, round(f, 6))
        1.0 0.001
        5.0 0.0002
        """
        from repyability.rbd.results import ExceedanceFrequencies

        of, costs = self._consequence(of)
        frequencies = self.outcome_frequencies(t).frequencies
        levels = np.unique([cost for cost in costs.values() if cost > 0.0])
        at_each = [
            [outcome for outcome, cost in costs.items() if cost == level]
            for level in levels
        ]
        shape = np.shape(next(iter(frequencies.values())))
        steps = np.array(
            [sum(frequencies[o] for o in outcomes) for outcomes in at_each]
        ).reshape((len(levels),) + shape)
        return ExceedanceFrequencies(
            levels=levels,
            # Added from the largest consequence down.
            frequencies=np.cumsum(steps[::-1], axis=0)[::-1],
            outcomes=at_each,
            of=of,
        )

    # -- uncertainty -----------------------------------------------------

    def sequence_frequencies_uncertainty(
        self,
        t: Optional[ArrayLike] = None,
        uncertainty: Optional[Mapping[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> "SequenceFrequencies":
        """How sure each sequence's frequency is: its spread over plausible
        models of the events and plausible frequencies of the initiating
        event (parameter uncertainty).

        As ``outcome_frequencies_uncertainty``, which says how the draws
        are made, for each path rather than each outcome.

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.
        uncertainty : dict, optional
            As for ``outcome_frequencies_uncertainty``.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) or ``"sobol"``, as for
            ``outcome_frequencies_uncertainty``.

        Returns
        -------
        SequenceFrequencies
            [`SequenceFrequencies`][repyability.SequenceFrequencies], each
            of its ``frequencies`` an
            [`UncertaintyResult`][repyability.UncertaintyResult]: the
            sequence's frequency in every draw (``samples``), with the
            tree's own models (``nominal``), and their summaries.

        Raises
        ------
        ValueError, NotImplementedError
            As ``outcome_frequencies_uncertainty``.

        Examples
        --------
        An operator fails with a probability known only to lie between 0.05
        and 0.15:

        >>> import scipy.stats as st
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.01), ("operator", 0.1)])
        >>> spread = tree.sequence_frequencies_uncertainty(
        ...     uncertainty={"operator": {"p": st.uniform(0.05, 0.1)}},
        ...     n_draws=10_000,
        ...     seed=1,
        ... )
        >>> both = spread.frequencies["failure", "failure"]
        >>> round(both.nominal, 6)  # 0.5 * 0.01 * 0.1
        0.0005
        >>> lower, upper = both.interval(0.9)
        >>> round(lower, 6), round(upper, 6)
        (0.000275, 0.000726)
        """
        from repyability import _et_uncertainty

        return _et_uncertainty.sequence_frequencies(
            self, t, uncertainty, n_draws, seed, sampling
        )

    def outcome_frequencies_uncertainty(
        self,
        t: Optional[ArrayLike] = None,
        uncertainty: Optional[Mapping[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> "OutcomeFrequencies":
        """How sure each outcome's frequency is: its spread over plausible
        models of the events and plausible frequencies of the initiating
        event (parameter uncertainty).

        Each of the ``n_draws`` draws gives every uncertain event one
        plausible model, the same in every heading that has it, and the
        initiating event a plausible frequency, and every sequence is
        worked out exactly for that draw, as ``outcome_frequencies`` works
        it out. The draws are of one tree at a time, so the outcomes'
        samples go together, draw by draw.

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``. May be left out when
            no event's probability, drawn or not, depends on time.
        uncertainty : dict, optional
            ``{event or tuple of events: uncertainty}``, as a fault tree's
            [`sf_uncertainty`][repyability.FaultTree.sf_uncertainty] takes
            it: ``"fit"`` for an event whose model is a surpyval fit (its
            parameters drawn from what the fit says of them), ``{parameter:
            distribution}``, or a list of models drawn from with
            replacement. The parameter of an event (or heading) given as a
            probability is ``"p"``. Events in a tuple are of one kind and
            share each draw. A repaired event's uncertainty is by role, as
            a diagram's component's is (``{"reliability": ...,
            "repairability": ...}``; see
            [`mean_availability_uncertainty`][repyability.RepairableRBD.mean_availability_uncertainty]),
            or its life's alone. A lognormal error factor is
            [`error_factor`][repyability.error_factor]. The initiating
            event is ``None``: ``{None: {"frequency": distribution}}``. What
            is not named keeps its value. By default, what the event tree
            and its headings' trees carry (their ``uncertainty``), and every
            other event whose model is a surpyval fit, as ``"fit"``; and,
            of an initiating event that is a fault tree, what that tree
            carries and its fits, drawn apart from the headings' events.
        n_draws : int, optional
            The number of draws, by default 1000. A repaired event drawn
            has its probability of being down worked out anew in each.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"`` for the points of a
            scrambled Sobol sequence, which cover the parameters more
            evenly.

        Returns
        -------
        OutcomeFrequencies
            [`OutcomeFrequencies`][repyability.OutcomeFrequencies], each of
            its ``frequencies`` an
            [`UncertaintyResult`][repyability.UncertaintyResult]: the
            outcome's frequency in every draw (``samples``), with the
            tree's own models (``nominal``), and summaries such as
            ``mean`` and ``interval``.

        Raises
        ------
        ValueError
            If ``uncertainty`` is empty, names an unknown event or one
            twice, or a tuple's events have different models; if an
            uncertainty cannot be drawn, or gives a value outside its
            parameter's range (a frequency below 0); if ``n_draws`` is not
            a positive integer; or if ``t`` is left out and an event's
            probability depends on time.
        NotImplementedError
            If the initiating event is a fault tree and is named here: that
            tree carries the uncertainty of its events, or its frequency can
            be given as a number.

        Examples
        --------
        A loss of cooling, about once in ten years (a gamma distribution
        with that mean), calls on injection and then on recirculation. Both
        need the one power supply, so its failure probability, known to
        within a factor of 3 either way, moves both at once:

        >>> import scipy.stats as st
        >>> from repyability import EventTree, FaultTree
        >>> injection = FaultTree(
        ...     {"no injection": ("or", ["pump A", "power"])},
        ...     {"pump A": 0.05, "power": 0.01},
        ... )
        >>> recirculation = FaultTree(
        ...     {"no recirculation": ("or", ["pump B", "power"])},
        ...     {"pump B": 0.1, "power": 0.01},
        ... )
        >>> tree = EventTree(
        ...     0.1,
        ...     [("injection", injection), ("recirculation", recirculation)],
        ...     {
        ...         ("success", "success"): "cooled",
        ...         ("success", "failure"): "damage",
        ...         ("failure", None): "damage",
        ...     },
        ... )
        >>> spread = tree.outcome_frequencies_uncertainty(
        ...     uncertainty={
        ...         "power": {"p": st.loguniform(0.01 / 3, 0.03)},
        ...         None: {"frequency": st.gamma(4, scale=0.025)},
        ...     },
        ...     n_draws=10_000,
        ...     seed=1,
        ... )
        >>> damage = spread.frequencies["damage"]
        >>> round(damage.nominal, 5), round(damage.mean, 5)
        (0.01536, 0.01543)
        >>> lower, upper = damage.interval(0.9)
        >>> round(lower, 4), round(upper, 4)
        (0.0053, 0.0302)
        """
        from repyability import _et_uncertainty

        return _et_uncertainty.outcome_frequencies(
            self, t, uncertainty, n_draws, seed, sampling
        )

    def expected_consequence_uncertainty(
        self,
        t: Optional[ArrayLike] = None,
        uncertainty: Optional[Mapping[Hashable, Any]] = None,
        *,
        of: Optional[str] = None,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> "ExpectedConsequence":
        """How sure the expected consequence (the total risk) is, and each
        outcome's part of it: their spread over plausible models of the
        events and plausible frequencies of the initiating event (parameter
        uncertainty).

        Each draw's is worked out exactly, as ``expected_consequence`` works
        it out, from the outcomes' frequencies in that draw, those of
        ``outcome_frequencies_uncertainty`` (which says how the draws are
        made). The consequences themselves are taken as given.

        Parameters
        ----------
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.
        uncertainty : dict, optional
            As for ``outcome_frequencies_uncertainty``.
        of : str, optional
            Which consequence, where the outcomes have several by name.
        n_draws : int, optional
            The number of draws, by default 1000.
        seed : int, optional
            Seeds the draws, for reproducible results.
        sampling : str, optional
            ``"random"`` (the default) or ``"sobol"``, as for
            ``outcome_frequencies_uncertainty``.

        Returns
        -------
        ExpectedConsequence
            [`ExpectedConsequence`][repyability.ExpectedConsequence], its
            ``total`` and each of its ``contributions``, ``shares`` and
            ``frequencies`` an
            [`UncertaintyResult`][repyability.UncertaintyResult]: the value
            in every draw (``samples``, which go together draw by draw), with
            the tree's own models (``nominal``), and their summaries.

        Raises
        ------
        ValueError, NotImplementedError
            As ``expected_consequence`` and
            ``outcome_frequencies_uncertainty``.

        Examples
        --------
        A gas release, about once in 100 years (a gamma distribution with
        that mean), that ignites with a probability between 0.05 and 0.15:

        >>> import scipy.stats as st
        >>> from repyability import EventTree
        >>> tree = EventTree(
        ...     0.01,
        ...     [("no ignition", 0.1), ("area clear", 0.2)],
        ...     {
        ...         ("success", None): "dispersed",
        ...         ("failure", "success"): "fire",
        ...         ("failure", "failure"): "fire among people",
        ...     },
        ...     {"fire": 1, "fire among people": 5},
        ... )
        >>> risk = tree.expected_consequence_uncertainty(
        ...     uncertainty={
        ...         "no ignition": {"p": st.uniform(0.05, 0.1)},
        ...         None: {"frequency": st.gamma(4, scale=0.0025)},
        ...     },
        ...     n_draws=8192,
        ...     seed=1,
        ...     sampling="sobol",
        ... )
        >>> round(risk.total.nominal, 4), round(risk.total.mean, 4)
        (0.0018, 0.0018)
        >>> lower, upper = risk.total.interval(0.9)
        >>> round(lower, 5), round(upper, 5)
        (0.00052, 0.00387)
        """
        from repyability import _et_uncertainty

        return _et_uncertainty.expected_consequence(
            self, t, uncertainty, of, n_draws, seed, sampling
        )

    # -- importance ------------------------------------------------------

    def _outcome_paths(
        self, outcome: Hashable, whose: str = "the event tree"
    ) -> List[Path]:
        """The paths of an ``outcome``, or, for one of the paths, that
        path alone."""
        paths = [p for p, o in self.sequences.items() if o == outcome]
        if not paths:
            paths = [p for p in self.sequences if p == outcome]
        if not paths:
            named = list(dict.fromkeys(self.sequences.values()))
            raise ValueError(
                f"{outcome!r} is not an outcome of {whose}: give one of "
                f"{named}, or one of its paths (see sequences)."
            )
        return paths

    def _given(self, outcome: Hashable, t) -> tuple:
        """The outcome's probability given the initiating event, and that
        with each event held occurred and held not occurred, from its
        sequences' trees conditioned on it (an event a sequence's tree does
        not have leaves it as it is); and the shape of ``t``."""
        paths = self._outcome_paths(outcome)
        times, shape = self._times(t)
        total: Any = np.zeros(shape)
        occurred = {e: np.zeros(shape) for e in self.events}
        not_occurred = {e: np.zeros(shape) for e in self.events}
        for path in paths:
            tree = self._sequence_tree(path, None)
            if tree is None:
                total = total + 1.0
                for e in self.events:
                    occurred[e] = occurred[e] + 1.0
                    not_occurred[e] = not_occurred[e] + 1.0
                continue
            given = tree.conditional_probabilities(times)
            top = np.asarray(given.top, dtype=float)
            total = total + top
            for e in self.events:
                occurred[e] = occurred[e] + np.asarray(
                    given.given_occurred.get(e, top), dtype=float
                )
                not_occurred[e] = not_occurred[e] + np.asarray(
                    given.given_not_occurred.get(e, top), dtype=float
                )
        return total, occurred, not_occurred, shape

    def _conditioned(self, outcome: Hashable, t) -> tuple:
        """``_given`` as frequencies: the outcome's, and with each event
        held occurred and held not occurred; and the shape of ``t``."""
        total, occurred, not_occurred, shape = self._given(outcome, t)
        f = self.frequency
        return (
            f * total,
            {e: f * v for e, v in occurred.items()},
            {e: f * v for e, v in not_occurred.items()},
            shape,
        )

    @staticmethod
    def _out(values: Dict[Hashable, Any], shape: tuple) -> dict:
        return {
            e: float(v) if shape == () else np.asarray(v).reshape(shape)
            for e, v in values.items()
        }

    def birnbaum_importance(
        self, outcome: Hashable, t: Optional[ArrayLike] = None
    ) -> dict:
        """Birnbaum importance of each basic event to an outcome's
        frequency: the outcome's frequency given that the event has
        occurred less that given that it has not, the rate at which the
        frequency rises with the event's probability.

        Exact: each of the outcome's sequences' trees conditioned on the
        event. An event can lower an outcome (a success branch needs it
        not to occur), so the importance can be negative.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.

        Returns
        -------
        dict
            ``{event: importance}`` over ``events``, in the outcome's
            frequency's unit: floats for a number ``t``, arrays for an
            array.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> b = tree.birnbaum_importance(("failure", "failure"))
        >>> round(b["relief"], 6)  # 0.5 * 0.1
        0.05
        """
        _, occurred, not_occurred, shape = self._conditioned(outcome, t)
        return self._out(
            {e: occurred[e] - not_occurred[e] for e in self.events}, shape
        )

    def improvement_potential(
        self, outcome: Hashable, t: Optional[ArrayLike] = None
    ) -> dict:
        """Improvement potential of each basic event to an outcome's
        frequency: how far the frequency would fall if the event never
        occurred, ``F - F given e did not occur``.

        Exact: the event's Birnbaum importance times its own probability.
        Negative for an event whose occurring lowers the outcome.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.

        Returns
        -------
        dict
            ``{event: importance}`` over ``events``, in the outcome's
            frequency's unit: floats for a number ``t``, arrays for an
            array.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> potential = tree.improvement_potential(("failure", "success"))
        >>> round(potential["alarm"], 6)  # all of it, 0.5 * 0.1 * 0.99
        0.0495
        """
        birnbaum = self.birnbaum_importance(outcome, t)
        return self._out(
            _measures.improvement_potential(birnbaum, self._failing(t)),
            np.shape(t) if t is not None else (),
        )

    def risk_achievement_worth(
        self, outcome: Hashable, t: Optional[ArrayLike] = None
    ) -> dict:
        """Risk achievement worth of each basic event to an outcome's
        frequency: how many times larger the frequency would be if the
        event had occurred for certain, ``F given e occurred / F``.

        Exact, on each of the outcome's sequences' trees conditioned on
        the event. Below 1 for an event whose occurring lowers the
        outcome. Where the outcome's frequency is 0 it is infinite, or NaN
        for an event that would not make it larger.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.

        Returns
        -------
        dict
            ``{event: worth}`` over ``events``: floats for a number ``t``,
            arrays for an array.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> raw = tree.risk_achievement_worth(("failure", "failure"))
        >>> round(raw["relief"], 6)  # 1 / 0.01
        100.0
        """
        total, occurred, _, shape = self._conditioned(outcome, t)
        return self._out(
            _measures.risk_achievement_worth(occurred, total), shape
        )

    def risk_reduction_worth(
        self, outcome: Hashable, t: Optional[ArrayLike] = None
    ) -> dict:
        """Risk reduction worth of each basic event to an outcome's
        frequency: how many times smaller the frequency would be if the
        event never occurred, ``F / F given e did not occur``.

        Exact, on each of the outcome's sequences' trees conditioned on
        the event. Infinite for an event the outcome cannot come about
        without; below 1 for one whose occurring lowers the outcome.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.

        Returns
        -------
        dict
            ``{event: worth}`` over ``events``: floats for a number ``t``,
            arrays for an array.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        Of the ways an alarm or a relief valve fails, 0.5 * (1 - 0.9 *
        0.99) a year, a valve that never failed would leave 0.5 * 0.1:

        >>> from repyability import EventTree
        >>> tree = EventTree(
        ...     0.5,
        ...     [("alarm", 0.1), ("relief", 0.01)],
        ...     {
        ...         ("success", "success"): "safe",
        ...         ("success", "failure"): "upset",
        ...         ("failure", None): "upset",
        ...     },
        ... )
        >>> round(tree.risk_reduction_worth("upset")["relief"], 6)
        1.09
        """
        total, _, not_occurred, shape = self._conditioned(outcome, t)
        return self._out(
            _measures.risk_reduction_worth(total, not_occurred), shape
        )

    def criticality_importance(
        self, outcome: Hashable, t: Optional[ArrayLike] = None
    ) -> dict:
        """Criticality importance of each basic event to an outcome's
        frequency: its Birnbaum importance times its own probability over
        the outcome's frequency, the relative change of the frequency for
        a small relative change of the event's probability.

        An outcome's frequency moves in a straight line with each event's
        probability, so here this is the same number as
        ``fussell_vesely``. NaN where the outcome's frequency is 0.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.

        Returns
        -------
        dict
            ``{event: importance}`` over ``events``: floats for a number
            ``t``, arrays for an array.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> critical = tree.criticality_importance(("failure", "success"))
        >>> round(critical["relief"], 6)  # -0.01 / 0.99
        -0.010101
        """
        total, occurred, not_occurred, shape = self._conditioned(outcome, t)
        return self._out(
            _measures.criticality_importance(
                {e: occurred[e] - not_occurred[e] for e in self.events},
                self._failing(t),
                total,
            ),
            shape,
        )

    def fussell_vesely(
        self, outcome: Hashable, t: Optional[ArrayLike] = None
    ) -> dict:
        """Fussell-Vesely importance of each basic event to an outcome's
        frequency: the share of the frequency that the event's occurring
        takes part in, ``(F - F given e did not occur) / F``.

        This is the form PSA codes report (``1 - 1 / RRW``), exact here on
        the sequences' trees conditioned on the event; under rare events
        it is the share of the outcome's minimal cut sets holding the
        event. Where a success branch needs the event not to occur, it can
        be negative. NaN where the outcome's frequency is 0.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.

        Returns
        -------
        dict
            ``{event: importance}`` over ``events``: floats for a number
            ``t``, arrays for an array.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> fv = tree.fussell_vesely(("failure", "failure"))
        >>> round(fv["relief"], 6)
        1.0
        """
        total, _, not_occurred, shape = self._conditioned(outcome, t)
        return self._out(
            _measures.fussell_vesely(
                {e: total - not_occurred[e] for e in self.events}, total
            ),
            shape,
        )

    def importances(
        self, outcome: Hashable, t: Optional[ArrayLike] = None
    ) -> "ImportanceTable":
        """Every importance measure of an outcome's frequency in one
        table: Birnbaum's, the improvement potential, the risk achievement
        and reduction worths, criticality and Fussell-Vesely, each exactly
        what its own method gives.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.

        Returns
        -------
        ImportanceTable
            [`ImportanceTable`][repyability.ImportanceTable]: ``measures``
            (``{method name: {event: value}}``) and ``rows()``, one plain
            dict per event for a table.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, or
            ``t`` is left out and an event's probability depends on time.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> table = tree.importances(("failure", "failure"))
        >>> row = table.rows()[1]
        >>> row["component"], round(row["risk_achievement_worth"], 6)
        ('relief', 100.0)
        """
        from repyability.rbd import _importances

        return _importances.table(
            self,
            {
                name: (lambda name: lambda: getattr(self, name)(outcome, t))(
                    name
                )
                for name in _importances.MEASURES
                if hasattr(self, name)
            },
            False,
        )

    # -- what moves the answer --------------------------------------------

    def parameter_sensitivity(
        self,
        outcome: Hashable,
        t: Optional[ArrayLike] = None,
        rel_step: Optional[float] = None,
    ) -> Dict[Any, Dict[str, Any]]:
        """The sensitivity of an outcome's frequency to each number the
        tree is made of: its derivative with respect to the initiating
        event's frequency, and to each parameter of the events' models.

        For the parameter of an event it is the event's exact Birnbaum
        importance times the slope of the event's own probability: its
        differences over smaller and smaller changes of the parameter, to
        no change, until they agree to 0.1% or better (one-sided at the
        end of the parameter's range). Where they do not it is NaN, with a
        warning: at the very time of a test, a slope in the test interval
        does not exist. For the initiating event it is the outcome's
        probability given that event. An event in several headings moves
        in all of them.
        [`levers`][repyability.EventTree.levers] lists the parameters, with
        their values and ranges, and
        [`with_levers`][repyability.EventTree.with_levers] builds the tree
        with them moved.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : array_like, optional
            Time/s, as for ``sequence_probabilities``.
        rel_step : float, optional
            The first and largest change of each parameter, as a share of
            its size (its value; 1 for the log of a time; for one at 0 the
            end of its range, or 1), by default 0.01. The slopes do not
            turn on it.

        Returns
        -------
        dict
            ``{event: {parameter: sensitivity}}``, by surpyval's parameter
            names (``p`` for an event or a heading given as a probability;
            a repaired event's with their role, ``reliability.alpha``),
            the initiating event's under ``None`` as ``frequency``: floats
            for a number ``t``, arrays for an array. An event whose model
            has no parameters to move is left out, as is an initiating
            event given as a fault tree (give its frequency as a number to
            move it).

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, ``t``
            is left out and an event's probability depends on time, or
            ``rel_step`` is not a number in ``(0, 0.5)``.

        Examples
        --------
        The frequency at which an alarm and then a relief valve fail, 0.5
        * 0.1 * 0.01, against each of the three numbers:

        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> slopes = tree.parameter_sensitivity(("failure", "failure"))
        >>> round(slopes[None]["frequency"], 6)  # 0.1 * 0.01
        0.001
        >>> round(slopes["alarm"]["p"], 6)  # 0.5 * 0.01
        0.005
        >>> round(slopes["relief"]["p"], 6)  # 0.5 * 0.1
        0.05
        """
        from repyability.rbd import _sensitivity, _slopes

        first = _slopes.first_step(rel_step)
        total, _, _, shape = self._given(outcome, t)
        birnbaum = self.birnbaum_importance(outcome, t)
        times, _ = self._pool._times(t)
        out: Dict[Any, Dict[str, Any]] = {}
        if self._has_own_frequency:
            out[None] = self._out({"frequency": total}, shape)
        for event in self.events:

            def alone(model, which=..., event=event):
                return _sensitivity._outcomes(event, model, times[which])

            # A frequency rises with the event as a reliability falls.
            worth = -np.asarray(birnbaum[event]).reshape(times.shape)
            slopes = _sensitivity._element_slopes(
                worth, self._event_model(event), alone, first
            )
            if slopes:
                out[event] = self._out(
                    {
                        name: each.reshape(shape)
                        for name, each in slopes.items()
                    },
                    shape,
                )
        _slopes.warn_undefined(out, times.reshape(shape), "t")
        return out

    def levers(self) -> List["Lever"]:
        """The numbers ``parameter_sensitivity`` moves, in the order it
        reports them: the initiating event's frequency, under ``None``
        (where it is a number, not a fault tree's), then each event's
        model's parameters, each a [`Lever`][repyability.Lever] with its
        value and range. Nothing is worked out;
        [`with_levers`][repyability.EventTree.with_levers] sets them.

        Returns
        -------
        list of Lever
            The levers, in ``parameter_sensitivity``'s order.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> for lever in tree.levers():
        ...     print(lever.key, lever.name, lever.value, lever.bounds)
        None frequency 0.5 (0.0, inf)
        alarm p 0.1 (0.0, 1.0)
        relief p 0.01 (0.0, 1.0)
        """
        from repyability.rbd import _sensitivity

        return _sensitivity.public_levers(self)

    def with_levers(self, values) -> "EventTree":
        """A copy of this event tree with numbers at new values, each moved
        as ``parameter_sensitivity`` moves it: an event's model rebuilt
        with the parameter changed, in every heading that has the event
        (one given as a probability keeps being one). ``levers()`` lists
        them.

        Parameters
        ----------
        values : dict
            Each new value, by its [`Lever`][repyability.Lever] (from
            ``levers()``) or by its ``(key, name)``, as
            ``parameter_sensitivity`` reports it.

        Returns
        -------
        EventTree
            The event tree with those numbers changed. It and its headings'
            trees carry what they did of the uncertainty of the others.

        Raises
        ------
        ValueError
            If the tree has no such lever, or a value is outside its range
            or refused by its model.
        TypeError
            If ``values`` is not a dict of numbers by lever.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> tested = tree.with_levers({("relief", "p"): 0.005})
        >>> tested.headings["relief"], tree.headings["relief"]
        (0.005, 0.01)
        >>> rarer = tree.with_levers({(None, "frequency"): 0.2})
        >>> rarer.frequency
        0.2
        """
        from repyability.rbd import _sensitivity

        return _sensitivity.with_levers(self, values)

    @staticmethod
    def _one_time(t, method: str) -> None:
        """Refuse a ``t`` that is not one time (or left out)."""
        if t is not None and (np.ndim(t) != 0 or not is_number(t)):
            raise ValueError(
                f"{method} takes one time t, got {t!r}: call it once for "
                "each time."
            )

    def _frequency_of(self, outcome: Hashable, t) -> float:
        """The frequency of an outcome, or of one of the paths, at the one
        time ``t``."""
        paths = self._outcome_paths(outcome)
        if paths == [outcome]:
            return self.sequence_frequencies(t).frequencies[paths[0]]
        return self.outcome_frequencies(t).frequencies[outcome]

    def tornado(
        self,
        outcome: Hashable,
        t: Optional[float] = None,
        *,
        ranges: Optional[dict] = None,
        relative: float = 0.1,
    ) -> "TornadoResult":
        """The numbers of a tornado chart: an outcome's frequency with each
        lever at its low and at its high, every other at its value, the
        levers sorted by how far they swing it.

        Where ``parameter_sensitivity`` gives each lever's slope, this
        gives what a range of it does: each end is the tree rebuilt with
        the lever there (as ``with_levers`` builds it), and its frequency
        worked out exactly. A lever's range is ``ranges[lever]`` where
        given, and otherwise a share ``relative`` of its scale either way:
        of its value, or for a parameter on a log scale (a LogNormal's
        ``mu``) of 1. A range is cut to the lever's range of values
        (``Lever.bounds``: a probability's to ``[0, 1]``), and its row says
        so. A lever at 0 has no relative change, so without a range it is
        listed in ``skipped``, as is one whose tree cannot be built or
        worked out at an end, with the reason.

        Parameters
        ----------
        outcome : Hashable
            One of the outcomes, or one of the paths for that sequence
            alone (see ``sequences``).
        t : float, optional
            One time. May be left out when no event's probability depends
            on time.
        ranges : dict, optional
            ``{lever: (low, high)}``, each lever by its
            [`Lever`][repyability.Lever] (from ``levers()``) or its
            ``(key, name)``.
        relative : float, optional
            The share of each lever's scale it moves either way where no
            range is given, in ``(0, 1)``; by default 0.1.

        Returns
        -------
        TornadoResult
            The base frequency, a [`TornadoRow`][repyability.TornadoRow]
            for each lever, the largest swing first, and those skipped.

        Raises
        ------
        ValueError
            If ``outcome`` is not an outcome or a path of the tree, ``t``
            is not one time (or is left out and an event's probability
            depends on it), or a range or share is not valid.

        Examples
        --------
        The relief valve's probability is known to a factor of 2 either
        way and the alarm's to a fifth; the initiating event moves by a
        tenth:

        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> result = tree.tornado(
        ...     ("failure", "failure"),
        ...     ranges={
        ...         ("relief", "p"): (0.005, 0.02),
        ...         ("alarm", "p"): (0.08, 0.12),
        ...     },
        ... )
        >>> for row in result.rows:
        ...     print(row.key, round(row.value_low, 6),
        ...           round(row.value_high, 6))
        relief 0.00025 0.001
        alarm 0.0004 0.0006
        None 0.00045 0.00055
        """
        from repyability.rbd import _sensitivity

        self._one_time(t, "tornado")
        self._outcome_paths(outcome)
        return _sensitivity._tornado(
            self,
            lambda tree: tree._frequency_of(outcome, t),
            "outcome_frequency",
            ranges,
            relative,
        )

    def compare(
        self,
        other: "EventTree",
        outcome: Hashable,
        t: Optional[float] = None,
        *,
        confidence: float = 0.95,
    ) -> "ConfidenceInterval":
        """How much more (or less) often an outcome comes about in this
        event tree than in ``other``: the exact difference of its
        frequencies, for two designs, or one before and after a change.

        Parameters
        ----------
        other : EventTree
            The event tree to compare with. Its headings may differ.
        outcome : Hashable
            An outcome of both trees, or one of the paths of both.
        t : float, optional
            One time. May be left out when no event's probability depends
            on time.
        confidence : float, optional
            The confidence level the result carries, by default 0.95; the
            difference is exact, so its interval is the difference itself.

        Returns
        -------
        ConfidenceInterval
            This tree's frequency less ``other``'s, exact
            (``method="exact"``, with no error).

        Raises
        ------
        TypeError
            If ``other`` is not an ``EventTree``.
        ValueError
            If ``outcome`` is not an outcome or a path of both trees, ``t``
            is not one time (or is left out and an event's probability
            depends on it), or ``confidence`` is not valid.

        Examples
        --------
        A second relief valve, on the outcome that both designs name:

        >>> from repyability import EventTree
        >>> def design(relief):
        ...     return EventTree(
        ...         0.5,
        ...         [("alarm", 0.1), ("relief", relief)],
        ...         {
        ...             ("success", None): "safe",
        ...             ("failure", "success"): "safe",
        ...             ("failure", "failure"): "release",
        ...         },
        ...     )
        >>> gain = design(0.01 * 0.01).compare(design(0.01), "release")
        >>> round(gain.estimate, 8), gain.method
        (-0.000495, 'exact')
        """
        from repyability.rbd import _paired

        _paired.check("exact", 1, confidence)
        _paired.same_kind(
            self, other, "an event tree compares with another event tree"
        )
        self._one_time(t, "compare")
        self._outcome_paths(outcome)
        other._outcome_paths(outcome, "the event tree compared with")
        return _paired.exact(
            self._frequency_of(outcome, t) - other._frequency_of(outcome, t),
            confidence,
        )

    # -- routes ----------------------------------------------------------

    def analysis_routes(self) -> AnalysisRoutes:
        """How each analysis of this event tree is computed, found without
        running it: exactly, numerically, by simulation, or not at all.

        Each is its sequences' trees' own (see ``sequence_tree``): the
        sequences' probabilities their ``top_event_probability``'s, the
        importances their ``conditional_probabilities``', the least exact
        of them; the frequencies take the initiator tree's
        ``system_failure_frequency`` in too. The spreads over uncertain
        events are simulated: their draws are, and each draw is worked out
        as the frequencies are.

        Returns
        -------
        AnalysisRoutes
            An [`AnalysisRoute`][repyability.AnalysisRoute] for each public
            analysis, by method name.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> tree.analysis_routes()["outcome_frequencies"].route
        'exact'
        """
        from repyability.rbd import routes

        trees = [
            tree
            for (_, approximation), tree in self._trees.items()
            if approximation is None and tree is not None
        ]
        reports = [tree.analysis_routes() for tree in trees]
        given = _worst(
            "Each sequence's tree by its decision diagram, exactly, "
            "shared events one event.",
            [r["top_event_probability"] for r in reports],
        )
        if isinstance(self.initiator, FaultTree):
            initiated = self.initiator.analysis_routes()
            frequency = _worst(
                "The initiator tree's long-run frequency times each "
                "sequence's probability.",
                [initiated["system_failure_frequency"], given],
            )
        else:
            frequency = AnalysisRoute(
                given.route,
                "The initiator's frequency times each sequence's "
                "probability. " + given.reason,
                given.nodes,
            )
        if given.route == routes.REFUSED:
            frequency = given
        spread = (
            frequency
            if frequency.route == routes.REFUSED
            else AnalysisRoute(
                routes.SIMULATED,
                "The events' models and the initiator's frequency drawn from "
                "their uncertainty, and for each draw: " + frequency.reason,
                frequency.nodes,
            )
        )
        importance = _worst(
            "Each of the outcome's sequences' trees conditioned on the "
            "event, exactly.",
            [r["conditional_probabilities"] for r in reports],
        )
        slope = (
            importance
            if importance.route == routes.REFUSED
            else AnalysisRoute(
                routes.NUMERICAL,
                "Each event's exact Birnbaum importance times the slope of "
                "its own probability in each parameter, by differences; "
                "by the initiator's frequency, exactly.",
                importance.nodes,
            )
        )

        def of_frequency(reason: str) -> AnalysisRoute:
            if frequency.route == routes.REFUSED:
                return frequency
            return dataclasses.replace(
                frequency, reason=reason + frequency.reason
            )

        costless = routes.refusal(self._require_consequences)
        return with_importances(
            {
                "sequence_probabilities": given,
                "sequence_frequencies": frequency,
                "outcome_frequencies": frequency,
                "sequence_frequencies_uncertainty": spread,
                "outcome_frequencies_uncertainty": spread,
                "birnbaum_importance": importance,
                "improvement_potential": importance,
                "risk_achievement_worth": importance,
                "risk_reduction_worth": importance,
                "criticality_importance": importance,
                "fussell_vesely": importance,
                "parameter_sensitivity": slope,
                "tornado": of_frequency(
                    "The outcome's frequency with each lever at its low and "
                    "at its high, the tree rebuilt: "
                ),
                "compare": of_frequency(
                    "The difference of the two trees' frequencies: "
                ),
                "expected_consequence": (
                    routes.refused(costless)
                    if costless
                    else of_frequency(
                        "Each outcome's frequency times its consequence: "
                    )
                ),
                "expected_consequence_uncertainty": (
                    routes.refused(costless) if costless else spread
                ),
                "exceedance_frequencies": (
                    routes.refused(costless)
                    if costless
                    else of_frequency(
                        "The frequencies of the outcomes at or above each "
                        "consequence, added up: "
                    )
                ),
            }
        )

    # -- saving ----------------------------------------------------------

    def to_dict(self) -> dict:
        """The event tree as a JSON-compatible dict (see ``from_dict``).

        Returns
        -------
        dict
            The initiator (a frequency, or its tree's ``to_dict()``), the
            headings in order (each a probability or its tree's
            ``to_dict()``), the paths with their outcomes, and the
            outcomes' consequences and the ``uncertainty`` the event tree
            was given, where there are any (saved as ``"version": 2``, which
            releases up to 0.21 do not check: they read such a tree without
            them). An uncertainty's distributions must be surpyval's.
        """
        from repyability._version import __version__
        from repyability.rbd.serialisation import _uncertainty_to_list

        def saved(model):
            if isinstance(model, FaultTree):
                return {"tree": model.to_dict()}
            return {"probability": model}

        more: Dict[str, Any] = {}
        if self.consequences:
            more["consequences"] = [
                {"outcome": outcome, "consequence": cost}
                for outcome, cost in self.consequences.items()
            ]
        if self.uncertainty:
            more["uncertainty"] = _uncertainty_to_list(
                self.uncertainty, self.events, []
            )
        return {
            "repyability_version": __version__,
            "type": "EventTree",
            **({"version": LATEST} if more else {}),
            **more,
            "initiator": (
                {"tree": self.initiator.to_dict()}
                if isinstance(self.initiator, FaultTree)
                else {"frequency": self.initiator}
            ),
            "headings": [
                {"heading": name, **saved(model)}
                for name, model in self.headings.items()
            ],
            "sequences": [
                {"path": list(path), "outcome": outcome}
                for path, outcome in self.sequences.items()
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EventTree":
        """Rebuild an event tree from ``to_dict``'s output.

        Parameters
        ----------
        d : dict
            As ``to_dict`` returns.

        Returns
        -------
        EventTree
            The event tree.

        Raises
        ------
        ValueError
            If ``d`` is not an event tree's dict, or was saved by a later
            version that this one cannot read.
        """
        from repyability.rbd.serialisation import (
            _node_name,
            _uncertainty_from_list,
        )

        if d.get("type") != "EventTree":
            raise ValueError(f"Not an event tree: type {d.get('type')!r}.")
        version = d.get("version", VERSION)
        if not is_whole(version) or version > LATEST:
            raise ValueError(
                "This event tree was saved by a later version (format "
                f"{version!r}); upgrade RePyability to read it."
            )

        def loaded(entry, number):
            if "tree" in entry:
                return FaultTree.from_dict(entry["tree"])
            return entry[number]

        return cls(
            loaded(d["initiator"], "frequency"),
            [
                (_node_name(h["heading"]), loaded(h, "probability"))
                for h in d["headings"]
            ],
            {
                tuple(s["path"]): _node_name(s["outcome"])
                for s in d["sequences"]
            },
            {
                _node_name(c["outcome"]): c["consequence"]
                for c in d.get("consequences", [])
            }
            or None,
            uncertainty=_uncertainty_from_list(d.get("uncertainty"), []),
        )

    def to_open_psa(
        self, t: Optional[float] = None, name: str = "event-tree"
    ) -> str:
        """The event tree as an Open-PSA Model Exchange Format (MEF)
        document, the XML that PRA tools read.

        Each heading is a functional event, and each fork on it collects
        the heading's top event on its failure path and the NOT of it on its
        success path. The heading trees are written as fault trees, as
        [`FaultTree.to_open_psa`][repyability.FaultTree.to_open_psa] writes
        them, and a heading given as a probability as a basic event of its
        name. Each outcome is a sequence (outcomes that are their paths are
        numbered, ``"S1"``, ...), with its consequence kept as an attribute.
        The initiating event is a parameter, its frequency: an initiator
        that is a fault tree is written as the frequency it works out to.
        The ``uncertainty`` that the event tree and its headings' trees
        carry is written as random deviates, as a fault tree's is.

        Parameters
        ----------
        t : float, optional
            A time at which to write every event's probability (a repaired
            event's unavailability), for events whose models the format has
            no expression for, each a number without its uncertainty; by
            default None: each event as its model.
        name : str, optional
            The event tree's name in the document, by default
            ``"event-tree"``.

        Returns
        -------
        str
            The document.

        Raises
        ------
        NotImplementedError
            For an event whose model or uncertainty the format has no
            expression for, as for ``FaultTree.to_open_psa``, and for an
            initiator that is a fault tree carrying an uncertainty, which
            its frequency does not hold; unless ``t`` is given.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.2, [("alarm", 0.1), ("relief", 0.01)])
        >>> text = tree.to_open_psa()
        >>> again = EventTree.from_open_psa(text)
        >>> again.headings
        {'alarm': 0.1, 'relief': 0.01}
        >>> again.outcome_frequencies().sequences["S4"]
        [('failure', 'failure')]
        """
        from repyability._et_open_psa import to_open_psa

        self._one_time(t, "to_open_psa")
        return to_open_psa(self, None if t is None else float(t), name)

    @classmethod
    def from_open_psa(
        cls,
        source,
        tree: Optional[str] = None,
        mission_time: Optional[float] = None,
        *,
        initiator: Union[str, float, FaultTree, None] = None,
    ) -> "EventTree":
        """Read an event tree from an Open-PSA Model Exchange Format (MEF)
        document: the inverse of ``to_open_psa``, and a way in for event
        trees that other PRA tools write.

        A functional event is read as a heading where each fork on it has
        two paths that are one another's complement: a formula
        (``collect-formula``) and its ``<not>``, or two factors
        (``collect-expression``) adding up to 1. The formula is the
        heading's fault tree, over the gates and events of all the
        document's fault trees, which are read as
        [`FaultTree.from_open_psa`][repyability.FaultTree.from_open_psa]
        reads them. The failure is the path whose state is ``failure``, or
        else the one with no ``<not>``. A functional event that asks
        something else on another path (a fraction that depends on what
        came before) is a heading for each, the second named after the
        first, ``"D/2"``. A path with no fork on a functional event, or one
        with a single path that collects nothing, does not ask it.

        Paths end in sequences, which are the outcomes: several paths may
        end in one. A ``define-branch`` is read wherever it is used, and a
        sequence that goes on to another event tree of the document as that
        tree's paths.

        A random deviate is read as its mean, wherever a fault tree's reader
        takes one and as the initiating event's frequency, and the event
        tree carries its distribution as its ``uncertainty``, ready for
        [`outcome_frequencies_uncertainty`][repyability.EventTree.outcome_frequencies_uncertainty].
        Events that use one ``parameter`` are drawn together, whichever
        headings they are in.

        Parameters
        ----------
        source : str, os.PathLike or file
            The document: its text, a path to a file holding it, or a file
            opened for reading.
        tree : str, optional
            The name of the ``define-event-tree`` to read; by default the
            document's only one.
        mission_time : float, optional
            The time at which to read a probability that is an expression of
            the mission time other than a life, as for a fault tree.
        initiator : str, float or FaultTree, optional
            The initiating event: by its name, where the document has
            several for the event tree; or its frequency (or the fault tree
            of it), in place of the document's or where it has none. By
            default the document's, from the parameter (or the basic event
            of one value) it is given as.

        Returns
        -------
        EventTree
            The event tree.

        Raises
        ------
        ValueError
            For a document that is not well-formed MEF, or declares a
            document type or an entity; that defines several event trees and
            no ``tree``, or no frequency for the initiating event and no
            ``initiator``; or whose branches form a loop or name what it
            does not define.
        NotImplementedError
            For what is not read, named with the reason: a fork of more
            than two paths, or of two that are not one another's complement
            (a success path that collects nothing); the instructions that
            change a fault tree along a path (``set-house-event``, ...) or
            choose (``if``, ``rule``); groups of initiating events,
            consequences, alignments and substitutions; and what a fault
            tree's reader does not take.

        Examples
        --------
        >>> from repyability import EventTree
        >>> text = '''<opsa-mef>
        ...   <define-event-tree name="release">
        ...     <define-functional-event name="ignition"/>
        ...     <define-sequence name="dispersed"/>
        ...     <define-sequence name="fire"/>
        ...     <initial-state>
        ...       <fork functional-event="ignition">
        ...         <path state="success">
        ...           <collect-expression><float value="0.9"/>
        ...           </collect-expression>
        ...           <sequence name="dispersed"/>
        ...         </path>
        ...         <path state="failure">
        ...           <collect-expression><float value="0.1"/>
        ...           </collect-expression>
        ...           <sequence name="fire"/>
        ...         </path>
        ...       </fork>
        ...     </initial-state>
        ...   </define-event-tree>
        ... </opsa-mef>'''
        >>> tree = EventTree.from_open_psa(text, initiator=0.02)
        >>> tree.sequences
        {('success',): 'dispersed', ('failure',): 'fire'}
        >>> tree.outcome_frequencies().frequencies["fire"]
        0.002
        """
        from repyability._et_open_psa import from_open_psa

        return from_open_psa(cls, source, tree, mission_time, initiator)

    def to_json(self, fp=None, **json_kwargs) -> Optional[str]:
        """The event tree as a JSON document (see ``to_dict``): returned,
        or written to ``fp``.

        Parameters
        ----------
        fp : str, path or file-like, optional
            Where to write the document, a path or a file opened for
            writing; by default it is returned.
        **json_kwargs
            Passed to ``json.dumps`` (``indent``, say).

        Returns
        -------
        str or None
            The document, or None when written to ``fp``.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(0.5, [("alarm", 0.1), ("relief", 0.01)])
        >>> EventTree.from_json(tree.to_json()).frequency
        0.5
        """
        return write_json(json.dumps(self.to_dict(), **json_kwargs), fp)

    @classmethod
    def from_json(cls, s) -> "EventTree":
        """Rebuild an event tree from ``to_json``'s document.

        Parameters
        ----------
        s : str, path or file-like
            The document, or a path or a file to read it from.

        Returns
        -------
        EventTree
            The event tree.
        """
        return cls.from_dict(json.loads(read_json(s)))

    def __repr__(self) -> str:
        return (
            f"EventTree(frequency={self.frequency!r}, headings="
            f"{list(self.headings)!r}, {len(self.sequences)} sequences)"
        )


def _initiator(initiator) -> Tuple[Any, float]:
    """The initiator as kept, and its frequency."""
    if isinstance(initiator, FaultTree):
        return initiator, float(initiator.system_failure_frequency())
    if not is_number(initiator) or not float(initiator) >= 0.0:
        raise ValueError(
            "initiator must be the initiating event's frequency, a number "
            "0 or more, or a FaultTree of repaired events whose long-run "
            f"frequency of its top event it is, got {initiator!r}."
        )
    if not np.isfinite(float(initiator)):
        raise ValueError(
            f"initiator must be a finite frequency, got {initiator!r}."
        )
    return float(initiator), float(initiator)


def _headings(headings) -> Dict[Hashable, Any]:
    """The headings as ``{name: FaultTree or probability}``, in order."""
    usage = (
        "headings must be a non-empty list of (name, FaultTree or "
        f"probability) pairs, got {headings!r}."
    )
    pairs = list(headings.items()) if isinstance(headings, Mapping) else None
    if pairs is None:
        try:
            pairs = [tuple(pair) for pair in headings]
        except TypeError:
            raise ValueError(usage) from None
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError(usage)
    out: Dict[Hashable, Any] = {}
    for name, model in pairs:
        try:
            hash(name)
        except TypeError:
            raise ValueError(
                f"A heading's name must be hashable, got {name!r}."
            ) from None
        if name is None:
            raise ValueError(
                "A heading may not be named None, which names the "
                "initiating event: rename it."
            )
        if name in out:
            raise ValueError(f"Heading {name!r} is given more than once.")
        out[name] = _heading(name, model)
    return out


def _heading(name, model):
    """A heading's model: a tree evaluated exactly, or a probability."""
    if isinstance(model, FaultTree):
        if model.is_dynamic:
            raise NotImplementedError(
                f"Heading {name!r}: a tree with dynamic gates (PAND, SPARE, "
                "SEQ) is not supported, as a sequence takes the NOT of a "
                "heading it succeeds, which has no agreed meaning over an "
                "order of failures. Ask the tree's top_event_probability "
                "and give the heading as that probability, if it shares "
                "no event with the others."
            )
        if model.ccf_groups:
            raise NotImplementedError(
                f"Heading {name!r}: a tree with common-cause groups is not "
                "supported, as a sequence's NOT gates do not take them. "
                "Write each shared cause as a basic event of its own "
                "under the members it fails (a shared event)."
            )
        if any(kind == "level" for kind, *_ in model.gates.values()):
            raise NotImplementedError(
                f"Heading {name!r}: a tree with level gates is not supported "
                "yet, as an event tree takes its events to have two states "
                "each. A sequence is a FaultTree of its own: the AND of the "
                "top event of each heading that fails and the NOT of that of "
                "each that succeeds, whose top_event_probability times the "
                "initiating event's frequency is the sequence's. Or give the "
                "heading as the tree's top_event_probability, if it shares "
                "no event with the others."
            )
        if model.repair_crews is not None:
            raise NotImplementedError(
                f"Heading {name!r}: a tree with repair_crews is not "
                "supported, as the events of a sequence's headings are "
                "taken to be repaired independently. Leave repair_crews "
                "out of the heading's tree."
            )
        return model
    if not is_number(model) or not 0.0 <= float(model) <= 1.0:
        raise ValueError(
            f"Heading {name!r} must be a FaultTree or the probability that "
            f"it fails, a number in [0, 1], got {model!r}."
        )
    return float(model)


def _same(a, b) -> bool:
    """Whether two events' models are one: one object, equal
    probabilities, or models saved alike."""
    if a is b:
        return True
    if is_distribution(a) or is_distribution(b):
        return a == b
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, float) and isinstance(b, float) and a == b
    from repyability.rbd._model_utils import SAVE_ERRORS
    from repyability.rbd.serialisation import (
        _serialise_component,
        serialise_model,
    )

    save = _serialise_component if isinstance(a, dict) else serialise_model
    if isinstance(a, dict) != isinstance(b, dict):
        return False
    try:
        return save(a) == save(b)
    except SAVE_ERRORS:
        return False


def _named_apart(heading, tree: FaultTree) -> Dict[Hashable, tuple]:
    """A heading tree's gates as given, each named ``(heading, gate)``."""

    def named(x):
        return (heading, x) if x in tree.gates else x

    out: Dict[Hashable, tuple] = {}
    for gate, spec in tree.gates.items():
        kind, *rest = spec
        if kind == "fdep":
            trigger, dependents = rest
            out[heading, gate] = (kind, named(trigger), list(dependents))
        else:
            *head, inputs = rest
            out[heading, gate] = (kind, *head, [named(x) for x in inputs])
    return out


def _sequences(headings: list, sequences) -> Dict[Path, Hashable]:
    """The paths and their outcomes, checked to partition the initiator;
    by default every combination its own outcome."""
    n = len(headings)
    if sequences is None:
        return {
            path: path
            for path in itertools.product(("success", "failure"), repeat=n)
        }
    if not isinstance(sequences, Mapping) or not sequences:
        raise ValueError(
            "sequences must be a non-empty dict {path: outcome}, each path "
            "a tuple of 'success', 'failure' or None (not asked) per "
            f"heading, got {sequences!r}."
        )
    out: Dict[Path, Hashable] = {}
    for path, outcome in sequences.items():
        if (
            not isinstance(path, tuple)
            or len(path) != n
            or any(branch not in BRANCHES for branch in path)
        ):
            raise ValueError(
                f"Path {path!r} must be a tuple of {n} entries, one per "
                f"heading {headings}, each 'success', 'failure' or None "
                "(the path does not ask the heading)."
            )
        out[path] = outcome
    paths = list(out)
    for a, b in itertools.combinations(paths, 2):
        if all(x is None or y is None or x == y for x, y in zip(a, b)):
            both = tuple(x if x is not None else y for x, y in zip(a, b))
            raise ValueError(
                f"Paths {a!r} and {b!r} overlap: the headings' outcome "
                f"{_filled(both)!r} is on both. Each combination of "
                "successes and failures must be on exactly one path."
            )
    covered = sum(2 ** path.count(None) for path in paths)
    if covered < 2**n:
        missing = _uncovered(paths, n)
        raise ValueError(
            f"The paths cover {covered} of the headings' {2 ** n} "
            f"combinations of successes and failures; "
            f"{missing!r} is on none. Add a path for it, with None where "
            "a heading is not asked."
        )
    return out


def _consequences(outcomes: List[Hashable], given) -> Dict[Hashable, Any]:
    """What each of the ``outcomes`` costs, checked, in their order: a
    number 0 or more each, or several by name, those left out left out."""
    if given is None:
        return {}
    if not isinstance(given, Mapping) or not given:
        raise ValueError(
            "consequences must be a non-empty dict {outcome: number}, or "
            "{outcome: {name: number}} where outcomes have several, got "
            f"{given!r}."
        )
    for outcome in given:
        if outcome not in outcomes:
            raise ValueError(
                f"consequences has {outcome!r}, which is not an outcome of "
                f"the event tree: its outcomes are {outcomes}."
            )
    named = {isinstance(cost, Mapping) for cost in given.values()}
    if len(named) > 1:
        raise ValueError(
            "Give every outcome its consequences the same way: a number "
            "each, or by name, {outcome: {name: number}}."
        )

    def number(cost, what: str) -> float:
        if not is_number(cost) or not 0.0 <= float(cost) < np.inf:
            raise ValueError(
                f"{what} must be a finite number 0 or more, got {cost!r}."
            )
        return float(cost)

    out: Dict[Hashable, Any] = {}
    for outcome in outcomes:
        if outcome not in given:
            continue
        cost = given[outcome]
        if not isinstance(cost, Mapping):
            out[outcome] = number(cost, f"The consequence of {outcome!r}")
            continue
        for name in cost:
            if not isinstance(name, str):
                raise ValueError(
                    f"The consequences of {outcome!r} must be named by "
                    f"text, got {name!r}."
                )
        if not cost:
            raise ValueError(
                f"The consequences of {outcome!r} are empty: give {{name: "
                "number}, or leave the outcome out."
            )
        out[outcome] = {
            name: number(value, f"The consequence {name!r} of {outcome!r}")
            for name, value in cost.items()
        }
    return out


def _filled(path: tuple) -> tuple:
    """A combination on a partial path: each heading not asked succeeds."""
    return tuple("success" if x is None else x for x in path)


def _uncovered(paths: List[Path], n: int) -> tuple:
    """A combination of successes and failures on none of ``paths``,
    found by splitting on each heading in turn."""
    prefix: List[str] = []
    live = paths
    for i in range(n):
        for branch in ("success", "failure"):
            narrowed = [p for p in live if p[i] in (None, branch)]
            room = 2 ** (n - i - 1)
            held = sum(2 ** p[i + 1 :].count(None) for p in narrowed)
            if held < room:
                prefix.append(branch)
                live = narrowed
                break
    return tuple(prefix)


def _worst(reason: str, parts: List[AnalysisRoute]) -> AnalysisRoute:
    """The route of a value made of ``parts``: the first refusal among
    them, or the least exact of their routes (exact where there are
    none)."""
    from repyability.rbd import routes

    if not parts:
        return AnalysisRoute(routes.EXACT, reason)
    for part in parts:
        if part.route == routes.REFUSED:
            return part
    order = (routes.EXACT, routes.NUMERICAL, routes.SIMULATED)
    worst = max(parts, key=lambda part: order.index(part.route))
    return AnalysisRoute(worst.route, f"{reason} {worst.reason}", worst.nodes)
