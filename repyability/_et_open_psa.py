"""An event tree as an Open-PSA Model Exchange Format (MEF) document, and
read from one.

The MEF (version 2.0d, chapter 7) writes an event tree as its functional
events (the headings), its sequences (the end states) and its initial
state: nested forks, each on a functional event, whose paths collect a
formula (a gate that fails, or its ``<not>``) or an expression (a factor
of the probability) and go on to another fork, to a sequence, or to a
branch defined once and used in several places. The formulas are over the
document's fault trees, read and written as a ``FaultTree``'s are
(``_ft_open_psa``). An initiating event names its event tree, and a
parameter that is its frequency.
"""

import re
from typing import (
    Any,
    Dict,
    Hashable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)
from xml.etree.ElementTree import Element
from xml.sax.saxutils import quoteattr

from repyability import _ft_open_psa
from repyability._ft_open_psa import (
    _REFERENCES,
    _WITHOUT,
    _checked_time,
    _deviate_text,
    _document,
    _expression,
    _float,
    _gate_definitions,
    _identifiers,
    _label,
    _number,
    _Numbers,
    _parsed,
    _restored,
)
from repyability.fault_tree import FaultTree

#: The attribute of a sequence that says what it costs, a number (and those
#: after it, "consequence-2", ... where it has several, each naming its
#: kind as its type).
_CONSEQUENCE = "consequence"


class _HeadingGate(NamedTuple):
    """A gate of a heading's fault tree, named apart from the gates of the
    others."""

    heading: Hashable
    gate: Hashable

    def __str__(self) -> str:
        return str(self.gate)


# -- writing ----------------------------------------------------------------


def to_open_psa(tree, t: Optional[float], name: str) -> str:
    """The MEF document of ``tree`` (see ``EventTree.to_open_psa``)."""
    name = _identifiers([name])[name]
    trees = {
        heading: model
        for heading, model in tree.headings.items()
        if isinstance(model, FaultTree)
    }
    events = dict(tree.events)
    if t is not None:
        events = {e: float(q) for e, q in tree._failing(t).items()}
    numbers = _Numbers(tree._pool if t is None else None)
    ids = numbers.ids = _identifiers(
        [
            _HeadingGate(h, g)
            for h, model in trees.items()
            for g in model._gates
        ]
        + list(events)
        + numbers.shared
    )
    headings = _identifiers(list(tree.headings))
    fails = {
        h: (
            f"<gate name={quoteattr(ids[_HeadingGate(h, trees[h].top)])}/>"
            if h in trees
            else f"<basic-event name={quoteattr(ids[h])}/>"
        )
        for h in tree.headings
    }
    outcomes = list(dict.fromkeys(tree.sequences.values()))
    if outcomes == list(tree.sequences):
        # Outcomes that are their paths, numbered as sequences are.
        ends = {path: f"S{i}" for i, path in enumerate(outcomes, 1)}
        notes = {
            path: ", ".join("not asked" if b is None else b for b in path)
            for path in outcomes
        }
    else:
        ends, notes = _identifiers(outcomes), {}

    def fork(at: int, paths: list, indent: str) -> List[str]:
        """The rest of the tree from the heading ``at`` on, for the
        ``paths`` that are still open there."""
        order = list(tree.headings)
        while at < len(order) and all(path[at] is None for path in paths):
            at += 1
        if at == len(order):
            end = quoteattr(ends[tree.sequences[paths[0]]])
            return [f"{indent}<sequence name={end}/>"]
        heading = order[at]
        lines = [
            f"{indent}<fork functional-event="
            f"{quoteattr(headings[heading])}>"
        ]
        for state in ("success", "failure"):
            formula = fails[heading]
            if state == "success":
                formula = f"<not>{formula}</not>"
            lines += [
                f'{indent}  <path state="{state}">',
                f"{indent}    <collect-formula>{formula}</collect-formula>",
                *fork(
                    at + 1,
                    [path for path in paths if path[at] in (state, None)],
                    indent + "    ",
                ),
                f"{indent}  </path>",
            ]
        return lines + [f"{indent}</fork>"]

    def defined(what: str, identifier: str, inside: str) -> str:
        return (
            f"    <define-{what} name={quoteattr(identifier)}>{inside}"
            f"</define-{what}>"
        )

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<opsa-mef>",
        '  <define-initiating-event name="initiating-event" event-tree='
        f'{quoteattr(name)}><parameter name="initiating-event-frequency"/>'
        "</define-initiating-event>",
        f"  <define-event-tree name={quoteattr(name)}>",
        *(
            defined("functional-event", headings[h], _label(h, headings))
            for h in tree.headings
        ),
        *(
            defined(
                "sequence",
                ends[outcome],
                _label(outcome, ends, notes.get(outcome, ""))
                + _costs(tree.consequences.get(outcome)),
            )
            for outcome in outcomes
        ),
        "    <initial-state>",
        *fork(0, list(tree.sequences), "      "),
        "    </initial-state>",
        "  </define-event-tree>",
    ]
    containers = _identifiers(list(trees))
    for heading, model in trees.items():
        within = {g: ids[_HeadingGate(heading, g)] for g in model._gates} | {
            e: ids[e] for e in model.events
        }
        lines += [
            f"  <define-fault-tree name={quoteattr(containers[heading])}>",
            *_gate_definitions(model._gates, within),
            "  </define-fault-tree>",
        ]
    basic = [
        defined(
            "basic-event",
            ids[e],
            _label(e, ids) + _expression(e, model, t, numbers),
        )
        for e, model in events.items()
    ]
    lines += [
        "  <model-data>",
        defined(
            "parameter", "initiating-event-frequency", _frequency(tree, t)
        ),
        *numbers.definitions(),
        *basic,
        "  </model-data>",
        "</opsa-mef>",
    ]
    return "\n".join(lines) + "\n"


def _frequency(tree, t: Optional[float]) -> str:
    """The expression of the initiating event's frequency."""
    if t is not None:
        return _float(tree.frequency)
    if isinstance(tree.initiator, FaultTree) and tree.initiator.uncertainty:
        raise NotImplementedError(
            "The initiating event is a fault tree that carries the "
            "uncertainty of its events, and the document has its frequency "
            "alone: give the event tree that frequency "
            "(initiator.system_failure_frequency()), and its distribution "
            "as uncertainty={None: {'frequency': distribution}}, "
            f"{_WITHOUT}."
        )
    if None not in tree.uncertainty:
        return _float(tree.frequency)
    return _deviate_text(
        tree.uncertainty[None]["frequency"],
        tree.frequency,
        "The frequency of the initiating event",
    )


def _costs(cost) -> str:
    """The attributes that keep what an outcome costs."""
    if cost is None:
        return ""
    named = cost if isinstance(cost, dict) else {None: cost}
    written = ""
    for i, (kind, value) in enumerate(named.items(), 1):
        key = _CONSEQUENCE if i == 1 else f"{_CONSEQUENCE}-{i}"
        written += (
            f'<attribute name="{key}" value={_number(value)}'
            + ("" if kind is None else f" type={quoteattr(str(kind))}")
            + "/>"
        )
    return f"<attributes>{written}</attributes>"


# -- reading ----------------------------------------------------------------

#: What the reader does not take, by element name, with the reason.
_REFUSED = {
    **dict.fromkeys(
        ("set-gate", "set-house-event", "set-basic-event", "set-parameter"),
        "it changes a fault tree for the rest of a path, and a heading here "
        "is one fault tree: define the changed tree as gates of its own, and "
        "collect those on that path",
    ),
    **dict.fromkeys(
        ("if", "block", "rule", "define-rule"),
        "of the instructions the reader takes collect-formula and "
        "collect-expression: write on each path what it collects there",
    ),
    "define-initiating-event-group": "an EventTree has one initiating "
    "event: give each of the group's its event-tree=, and read the tree for "
    "one at a time (initiator=)",
    **dict.fromkeys(
        ("define-consequence", "define-consequence-group"),
        "an outcome here is the sequence its paths end in: end the paths of "
        "one consequence in one sequence, or add their frequencies up",
    ),
    "define-alignment": "a model's phases each change its fault trees: "
    "write the model of one phase, and read that",
    "define-substitution": "a substitution (a delete term, a recovery rule "
    "or an exchange) rewrites the sequences once they are worked out, and "
    "here each is worked out as the document's formulas say: write it into "
    "the gates",
}

#: What an event tree holds.
_EVENT_TREE = (
    "define-functional-event",
    "define-sequence",
    "define-branch",
    "initial-state",
)

#: How far a fork's success factor may be from 1 less its failure's, as a
#: share of itself: the two are complements, written in decimals.
_COMPLEMENT = 1e-6


def _refuse(element: str, where: str) -> None:
    raise NotImplementedError(
        f"{where}: <{element}> is not read: {_REFUSED[element]}."
    )


def _parts(element) -> list:
    """What an element holds besides its label and attributes."""
    return [e for e in element if e.tag not in ("label", "attributes")]


def _by_name(elements, kind: str) -> dict:
    """The definitions ``elements`` by their names, each given once."""
    out: Dict[str, Any] = {}
    for element in elements:
        name = element.get("name")
        if not name:
            raise ValueError(
                f'A <{element.tag}> has no name: give it name="...".'
            )
        if name in out:
            raise ValueError(
                f"The {kind} {name!r} is defined twice: keep one definition."
            )
        out[name] = element
    return out


def _names(definitions: dict) -> Dict[str, Hashable]:
    """The names of the ``definitions``, from their labels where the writer
    had to make them identifiers."""
    return _restored(
        {i: element.findtext("label") for i, element in definitions.items()}
    )


def _named_once(root) -> None:
    """Give every gate, event and parameter of the document's fault trees
    one name, however it is referred to: its own or, declared private to
    its fault tree, its path (``"tree.gate"``)."""

    def kind(element) -> Optional[str]:
        tag = element.tag.removeprefix("define-")
        if tag in _REFERENCES:
            return "event"
        return tag if tag == "parameter" else None

    once = {
        (kind(e), tree.get("name"), e.get("name")): (
            f"{tree.get('name')}.{e.get('name')}"
            if e.get("role") == "private"
            else e.get("name")
        )
        for tree in root.iterfind("define-fault-tree")
        for e in tree
    }
    for child in root:
        owner = child.get("name") if child.tag == "define-fault-tree" else None
        for e in child.iter():
            name = e.get("name")
            if kind(e) is None or name is None:
                continue
            tree, _, last = name.rpartition(".")
            path = once.get((kind(e), tree, last), name)
            e.set("name", once.get((kind(e), owner, name), path))


def _form(element) -> tuple:
    """A formula in one form, to compare it with others: its references by
    name, and each negation as a NOT of what it negates."""
    if element.tag in _REFERENCES:
        return ("event", element.get("name"))
    inputs = tuple(_form(e) for e in _parts(element))
    if element.tag == "not" and len(inputs) == 1:
        return _negated(inputs[0])
    if element.tag in ("nand", "nor"):
        plain = "and" if element.tag == "nand" else "or"
        return ("not", (plain, (), inputs))
    return (element.tag, tuple(sorted(element.attrib.items())), inputs)


def _negated(form: tuple) -> tuple:
    return form[1] if form[0] == "not" else ("not", form)


#: A heading as it is read: its event tree and functional event, and which
#: of the things asked under that functional event it asks.
_Heading = Tuple[str, str, int]


class _Reader:
    """An event tree of a document: the ways through it, and what each of
    its headings asks."""

    def __init__(self, root, mission_time: Optional[float]):
        self.mission_time = mission_time
        trees, initiating, rest = [], [], Element("opsa-mef")
        _named_once(root)
        every = Element("define-fault-tree", name="fault trees")
        rest.append(every)
        for child in root:
            if child.tag == "define-event-tree":
                trees.append(child)
            elif child.tag == "define-initiating-event":
                initiating.append(child)
            elif child.tag in _REFUSED:
                _refuse(child.tag, "The document")
            elif child.tag == "define-fault-tree":
                every.extend(_parts(child))
            else:
                rest.append(child)
        #: The document's fault trees, as one.
        self.model = _ft_open_psa._Reader(rest, None, mission_time)
        self.trees = _by_name(trees, "event tree")
        self.initiating = _by_name(initiating, "initiating event")
        for name, tree in self.trees.items():
            for part in _parts(tree):
                if part.tag in _REFUSED:
                    _refuse(part.tag, f"Event tree {name!r}")
                if part.tag not in _EVENT_TREE:
                    raise ValueError(
                        f"Event tree {name!r} has an element <{part.tag}>, "
                        "which is not MEF."
                    )
        self.sequences = _by_name(
            (s for t in trees for s in t.iterfind("define-sequence")),
            "sequence",
        )
        #: What is asked under each functional event of the event trees
        #: walked, in the order of their definition, and its name.
        self.asked: Dict[Tuple[str, str], List[tuple]] = {}
        self.names: Dict[Tuple[str, str], Hashable] = {}
        self.bodies: Dict[tuple, Any] = {}  # a formula's form: its element

    # -- the ways through ---------------------------------------------------

    def ways(self, name: str, within: tuple = ()) -> Iterator[tuple]:
        """Every way through the event tree ``name``: the branch taken at
        each heading it asks, ``{heading: branch}``, and the sequence it
        ends in. ``within`` is the event trees and branches it goes on
        from."""
        tree = self.trees[name]
        events = _by_name(
            tree.iterfind("define-functional-event"), "functional event"
        )
        for event, called in _names(events).items():
            self.asked.setdefault((name, event), [])
            self.names[name, event] = called
        state = tree.find("initial-state")
        if state is None:
            raise ValueError(
                f"Event tree {name!r} has no <initial-state>, which holds "
                "its forks."
            )
        yield from self._from(
            state,
            name,
            f"The initial state of event tree {name!r}",
            self._into(within, f"event tree {name!r}"),
        )

    @staticmethod
    def _into(within: tuple, here: str) -> tuple:
        if here in within:
            loop = [*within[within.index(here) :], here]
            raise ValueError(
                f"The document goes round in a loop, {' -> '.join(loop)}: "
                "an event tree's branches must end in sequences."
            )
        return (*within, here)

    @staticmethod
    def _split(branch, where: str) -> Tuple[list, Any]:
        """The instructions of a branch, and what it ends in."""
        parts = _parts(branch)
        if not parts or parts[-1].tag not in ("fork", "sequence", "branch"):
            raise ValueError(
                f"{where} must end in a <fork>, a <sequence> or a <branch>."
            )
        for part in parts[:-1]:
            if part.tag in _REFUSED:
                _refuse(part.tag, where)
            if part.tag not in ("collect-formula", "collect-expression"):
                raise ValueError(
                    f"{where} has a <{part.tag}>, which does not belong "
                    "there: a branch collects formulas and expressions, and "
                    "ends in a <fork>, a <sequence> or a <branch>."
                )
        return parts[:-1], parts[-1]

    def _from(
        self, branch, tree: str, where: str, within: tuple
    ) -> Iterator[tuple]:
        """Every way on from an initial state or a ``define-branch`` of the
        event ``tree``."""
        instructions, end = self._split(branch, where)
        if instructions:
            raise NotImplementedError(
                f"{where} has a <{instructions[0].tag}> before its fork, "
                "which is not read: a heading is asked at a fork, so collect "
                "it on the paths of one (and give the initiating event its "
                "frequency)."
            )
        yield from self._to(end, tree, where, within)

    def _to(self, end, tree: str, where: str, within: tuple) -> Iterator:
        """Every way on from the ``end`` of a branch: a fork, a sequence, or
        a branch by its name."""
        name = end.get("name")
        if end.tag == "fork":
            yield from self._fork(end, tree, within)
            return
        if end.tag == "sequence":
            yield from self._sequence(name, where, within)
            return
        branches = _by_name(
            self.trees[tree].iterfind("define-branch"), "branch"
        )
        if name not in branches:
            raise ValueError(
                f"{where} goes on to the branch {name!r}, which event tree "
                f"{tree!r} does not define: it has {list(branches)}."
            )
        yield from self._from(
            branches[name],
            tree,
            f"The branch {name!r} of event tree {tree!r}",
            self._into(within, f"branch {name!r} of {tree!r}"),
        )

    def _sequence(
        self, name: str, where: str, within: tuple
    ) -> Iterator[tuple]:
        """The end of a way: a sequence, or the event tree it links to."""
        if name not in self.sequences:
            raise ValueError(
                f"{where} ends in the sequence {name!r}, which the document "
                "does not define: add its <define-sequence>."
            )
        parts = _parts(self.sequences[name])
        if not parts:
            yield {}, name
            return
        here = f"Sequence {name!r}"
        if [part.tag for part in parts] != ["event-tree"]:
            tag = next(p.tag for p in parts if p.tag != "event-tree")
            if tag in _REFUSED:
                _refuse(tag, here)
            raise NotImplementedError(
                f"{here} has a <{tag}>, which is not read: a sequence ends a "
                "path, or goes on to one <event-tree>."
            )
        linked = parts[0].get("name")
        if linked not in self.trees:
            raise ValueError(
                f"{here} goes on to the event tree {linked!r}, which the "
                f"document does not define: it has {list(self.trees)}."
            )
        yield from self.ways(linked, within)

    def _fork(self, fork, tree: str, within: tuple) -> Iterator[tuple]:
        event = fork.get("functional-event")
        where = f"The fork on {event!r}"
        if (tree, event) not in self.asked:
            raise ValueError(
                f"{where} is on no functional event of event tree {tree!r}: "
                "add its <define-functional-event>."
            )
        states: List[str] = []
        collected: List[Any] = []
        ends = []
        for path in _parts(fork):
            if path.tag != "path":
                raise ValueError(
                    f"{where} has a <{path.tag}>, where MEF has its <path>s."
                )
            states.append(str(path.get("state")))
            of = f"{where}, on its path {states[-1]!r},"
            instructions, end = self._split(path, of)
            collected.append(self._collected(instructions, of))
            ends.append((end, of))
        if collected == [None]:
            # Passed by: the functional event is not asked on this way.
            yield from self._to(ends[0][0], tree, ends[0][1], within)
            return
        failure = self._failure(states, collected, where)
        asks, known = collected[failure], self.asked[tree, event]
        if asks not in known:
            known.append(asks)
        heading = (tree, event, known.index(asks))
        for i, (end, of) in enumerate(ends):
            branch = "failure" if i == failure else "success"
            for way, sequence in self._to(end, tree, of, within):
                if any(later[:2] == heading[:2] for later in way):
                    raise ValueError(
                        f"The functional event {event!r} is asked twice on "
                        "one way through the event tree: ask it once."
                    )
                yield {heading: branch, **way}, sequence

    # -- what a fork asks ---------------------------------------------------

    def _collected(self, instructions: list, where: str) -> Optional[tuple]:
        """What a path collects: ``("formula", its form)``,
        ``("expression", its value)``, or None for nothing."""
        if not instructions:
            return None
        body = [e for part in instructions for e in _parts(part)]
        if len(instructions) > 1 or len(body) != 1:
            raise NotImplementedError(
                f"{where} collects {len(body)} formula(s) or expression(s) "
                f"in {len(instructions)} instruction(s), and a heading asks "
                "one thing: write them as one (an <and>, a <mul>)."
            )
        if instructions[0].tag == "collect-formula":
            form = _form(body[0])
            self.bodies.setdefault(form, body[0])
            return "formula", form
        value = self.model._expression(body[0], where)
        if value.timed and self.mission_time is None:
            raise ValueError(
                f"{where} collects an expression of the mission time: pass "
                "mission_time to read it at that time."
            )
        return "expression", float(value.at(self.mission_time))

    @staticmethod
    def _failure(states: List[str], collected: list, where: str) -> int:
        """Which of a fork's two paths is the heading's failure; refused
        where they are not one another's complement."""
        if len(states) != 2:
            raise NotImplementedError(
                f"{where} has {len(states)} path(s), and a heading here "
                "succeeds or fails: write it as forks of two paths."
            )
        silent = [s for s, what in zip(states, collected) if what is None]
        if silent:
            raise NotImplementedError(
                f"{where} collects nothing on its path(s) {silent}, so its "
                "sequences are not told apart: collect the failure's formula "
                "on one path and the <not> of it on the other (or a factor "
                "and 1 less it)."
            )
        lower = [state.lower() for state in states]
        named = sorted(lower) == ["failure", "success"]
        (kind, a), (other, b) = collected
        if kind != other or (kind == "formula" and a != _negated(b)):
            raise NotImplementedError(
                f"{where} collects on its paths {states} two things that are "
                "not one another's complement: collect a formula on the "
                "failure's path and the <not> of the same formula on the "
                "success's."
            )
        if kind == "formula":
            return lower.index("failure") if named else int(b[0] != "not")
        if not named:
            raise NotImplementedError(
                f"{where} collects factors on its paths {states}, which do "
                "not say which is the failure: name the states success and "
                "failure."
            )
        failure = lower.index("failure")
        fails, works = (a, b) if failure == 0 else (b, a)
        if not (
            min(a, b) >= 0.0
            and abs(1.0 - fails - works) <= _COMPLEMENT * works
        ):
            raise ValueError(
                f"{where} has the factors {a!r} and {b!r}, which are not "
                "probabilities adding up to 1: a heading succeeds or fails, "
                "so write one as 1 less the other."
            )
        return failure

    # -- the event tree -----------------------------------------------------

    def event_tree(self, name: str) -> tuple:
        """The headings of the event tree ``name``, its paths with their
        outcomes, the outcomes' consequences, and the uncertainty of the
        numbers read."""
        ways = list(self.ways(name))
        if not any(self.asked.values()):
            raise ValueError(
                f"Event tree {name!r} has no <fork>: its initial state leads "
                "straight to a sequence and no functional event is asked, "
                "where an EventTree has at least one heading. Give the event "
                "tree a fork on a functional event."
            )
        called = self._called()
        headings = {
            called[tree, event, i]: self._heading(called[tree, event, i], asks)
            for (tree, event), known in self.asked.items()
            for i, asks in enumerate(known)
        }
        outcomes = _names(self.sequences)
        paths = {
            tuple(way.get(heading) for heading in called): outcomes[end]
            for way, end in ways
        }
        costs = {
            outcomes[end]: cost
            for end, element in self.sequences.items()
            if outcomes[end] in paths.values()
            and (cost := _read_costs(element)) is not None
        }
        return (
            _as_layers(headings),
            paths,
            costs or None,
            self.model._uncertainty({}),
        )

    def _called(self) -> Dict[_Heading, Hashable]:
        """Each heading's name, in the order of the functional events: its
        functional event's, and for a second thing asked under it (or a
        second of the name) the name with a number after it."""
        plain = list(self.names.values())
        out: Dict[_Heading, Hashable] = {}
        for (tree, event), known in self.asked.items():
            for i in range(len(known)):
                name, n = self.names[tree, event], 1
                while name in out.values() or (n > 1 and name in plain):
                    n += 1
                    name = f"{self.names[tree, event]}/{n}"
                out[tree, event, i] = name
        return out

    def _heading(self, name: Hashable, asks: tuple):
        """What the heading ``name`` asks, as an ``EventTree`` takes it: the
        failure's probability, or the fault tree of its formula."""
        kind, what = asks
        if kind == "expression":
            return what
        body, model = self.bodies[what], self.model
        top = body.get("name")
        if body.tag not in ("gate", "event") or top not in model.gates:
            # A gate of its own, named for the heading.
            taken = {*model.labels, *_restored(model.labels).values()}
            top, n = str(name), 1
            while top in taken:
                top, n = f"{name}/{n}", n + 1
            model.gates[top] = Element("define-gate", name=top)
            model.gates[top].append(body)
            model.labels[top] = None
        specs, events, top, groups, uncertainty = self.model.tree(top)
        return FaultTree(
            specs,
            events,
            top=top,
            ccf_groups=groups or None,
            uncertainty=uncertainty or None,
        )

    # -- the initiating event -----------------------------------------------

    def frequency(self, tree: str, initiator: Optional[str]) -> float:
        """The frequency of the event ``tree``'s initiating event: the one
        named ``initiator``, or the document's only one for it. What it is
        drawn from where it is a deviate is kept as the event None's."""
        if initiator is not None and initiator not in self.initiating:
            raise ValueError(
                f"The document has no initiating event {initiator!r}: it has "
                f"{list(self.initiating)}."
            )
        named = [
            name
            for name, element in self.initiating.items()
            if element.get("event-tree", tree) == tree
            and initiator in (None, name)
        ]
        if len(named) > 1:
            raise ValueError(
                f"Event tree {tree!r} has the initiating events {named}: name "
                "the one to read it for, initiator=."
            )
        if not named:
            raise ValueError(
                f"The document has no initiating event"
                f"{'' if initiator is None else f' {initiator!r}'} for event "
                f"tree {tree!r}: give its frequency, initiator=."
            )
        name = named[0]
        where = f"Initiating event {name!r}"
        parts = _parts(self.initiating[name])
        if not parts:
            raise ValueError(
                f"{where} has no frequency in the document: give it, "
                "initiator=."
            )
        if len(parts) > 1 or parts[0].tag in (
            "gate",
            "consequence",
            "consequence-group",
        ):
            raise NotImplementedError(
                f"{where} is given as {[part.tag for part in parts]}, which "
                "is not read: an event tree here starts from a frequency, "
                "a <parameter> or a <basic-event> of one value. Give the "
                "frequency, or a FaultTree whose top event is the initiating "
                "event, as initiator=."
            )
        if parts[0].tag == "basic-event":
            event = parts[0].get("name")
            if event not in self.model.events:
                raise ValueError(
                    f"{where} is the basic event {event!r}, which the "
                    "document does not define: add its <define-basic-event>."
                )
            value = self.model.model(event, event)
            if not isinstance(value, float):
                raise NotImplementedError(
                    f"{where} is the basic event {event!r}, whose probability "
                    "grows with the mission time: give the frequency, "
                    "initiator=."
                )
            uncertain = self.model.drawn.pop((event, None), {}).get("p")
        else:
            value, uncertain = self.model._uncertain(parts[0], where)
        if uncertain is not None:
            self.model.drawn[None, None] = {"frequency": uncertain}
        return value


def _as_layers(headings: dict) -> dict:
    """The ``headings``, each fault tree of one event of the heading's own
    name, a probability no other heading has, as that probability."""

    def layer(name: Hashable, model):
        if (
            isinstance(model, FaultTree)
            and list(model.gates.values()) == [("or", [name])]
            and isinstance(model.events[name], float)
            and not any(
                name in other.events
                for other in headings.values()
                if isinstance(other, FaultTree) and other is not model
            )
        ):
            return model.events[name]
        return model

    return {name: layer(name, model) for name, model in headings.items()}


def _read_costs(sequence):
    """What a sequence costs, by its attributes (see ``_costs``), or None."""
    costs = {}
    for attribute in sequence.iterfind("attributes/attribute"):
        if re.fullmatch(
            _CONSEQUENCE + r"(-\d+)?", attribute.get("name") or ""
        ):
            try:
                value = float(attribute.get("value") or "")
            except ValueError:
                continue  # another tool's words
            costs[attribute.get("type")] = value
    return costs.get(None) if None in costs else costs or None


def from_open_psa(cls, source, tree, mission_time, initiator):
    """The ``EventTree`` of an MEF document (see
    ``EventTree.from_open_psa``)."""
    if tree is not None and not isinstance(tree, str):
        raise TypeError(f"tree must be an event tree's name, got {tree!r}.")
    reader = _Reader(_parsed(_document(source)), _checked_time(mission_time))
    names = list(reader.trees)
    if not names:
        raise ValueError(
            "The document defines no event tree: read a fault tree with "
            "FaultTree.from_open_psa."
        )
    if tree is None:
        if len(names) > 1:
            raise ValueError(
                f"The document defines {len(names)} event trees, {names}: "
                "name the one to read, tree=."
            )
        tree = names[0]
    elif tree not in names:
        raise ValueError(
            f"The document has no event tree {tree!r}: it has {names}."
        )
    if initiator is None or isinstance(initiator, str):
        initiator = reader.frequency(tree, initiator)
    *given, uncertainty = reader.event_tree(tree)
    return cls(initiator, *given, uncertainty=uncertainty or None)
