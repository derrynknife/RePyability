"""Event trees written to and read from Open-PSA (MEF) documents.

What the writer writes is checked against the document walked by the
format's own words: for every state of its basic events, in exact
arithmetic, along the paths whose formulas the state makes true. What the
reader reads is checked against the tree it was written from, on every
event tree of the catalogue, and on documents written by hand against
values worked out by hand; what it does not take is refused by name.
"""

import io
import itertools
from fractions import Fraction
from xml.etree import ElementTree

import numpy as np
import pytest
import surpyval as surv

from repyability import EventTree, FaultTree
from repyability._et_open_psa import _REFUSED
from repyability.tests.catalogue import event_tree_kinds
from repyability.tests.test_event_tree import shared_tree

E, W = surv.Exponential.from_params, surv.Weibull.from_params
KINDS = event_tree_kinds()


# -- documents by hand --------------------------------------------------------


def document(initial, functional="FGH", sequences="ST", *, inside="", rest=""):
    """A document of one event tree, ``"tree"``, with the ``initial`` state
    given, functional events and sequences of one letter each, what else is
    ``inside`` the event tree and the ``rest`` of the model."""
    return (
        '<opsa-mef><define-event-tree name="tree">'
        + "".join(f'<define-functional-event name="{f}"/>' for f in functional)
        + "".join(f'<define-sequence name="{s}"/>' for s in sequences)
        + f"{inside}<initial-state>{initial}</initial-state>"
        + f"</define-event-tree>{rest}</opsa-mef>"
    )


def fork(event, *paths):
    return f'<fork functional-event="{event}">{"".join(paths)}</fork>'


def path(state, collected, end):
    """A path to a ``<fork>`` or ``<branch>`` given, or to a sequence by
    its name."""
    if not end.startswith("<"):
        end = f'<sequence name="{end}"/>'
    return f'<path state="{state}">{collected}{end}</path>'


def formula(inside):
    return f"<collect-formula>{inside}</collect-formula>"


def factor(value):
    return f'<collect-expression><float value="{value}"/></collect-expression>'


def event(name, kind="basic-event"):
    return f'<{kind} name="{name}"/>'


def asks(name, asked, success, failure):
    """A fork on ``name`` that asks whether the formula ``asked`` holds."""
    return fork(
        name,
        path("success", formula(f"<not>{asked}</not>"), success),
        path("failure", formula(asked), failure),
    )


def data(**probabilities):
    return (
        "<model-data>"
        + "".join(
            f'<define-basic-event name="{e}"><float value="{q}"/>'
            "</define-basic-event>"
            for e, q in probabilities.items()
        )
        + "</model-data>"
    )


def walked(text):
    """``{sequence: probability}``, given the initiating event, of a
    document whose events are numbers: for each state of the events, the
    paths its formulas are true on, each at the product of the factors
    collected there."""
    root = ElementTree.fromstring(text)

    def parts(element):
        return [e for e in element if e.tag not in ("label", "attributes")]

    def by_name(tag):
        return {e.get("name"): e for e in root.iter(f"define-{tag}")}

    gates, branches, ends = map(by_name, ("gate", "branch", "sequence"))
    q = {
        name: Fraction(parts(e)[0].get("value"))
        for name, e in by_name("basic-event").items()
    }

    def holds(f, failed):
        if f.tag in ("basic-event", "gate", "event"):
            name = f.get("name")
            if name in gates:
                return holds(parts(gates[name])[0], failed)
            return name in failed
        inputs = [holds(e, failed) for e in parts(f)]
        return {
            "not": lambda: not inputs[0],
            "or": lambda: any(inputs),
            "and": lambda: all(inputs),
            "atleast": lambda: sum(inputs) >= int(f.get("min")),
        }[f.tag]()

    out = dict.fromkeys(ends, Fraction(0))

    def walk(branch, failed, weight):
        *instructions, end = parts(branch)
        for instruction in instructions:
            (body,) = instruction
            if instruction.tag == "collect-expression":
                weight *= Fraction(body.get("value"))
            elif not holds(body, failed):
                return
        if end.tag == "sequence":
            out[end.get("name")] += weight
        elif end.tag == "branch":
            walk(branches[end.get("name")], failed, weight)
        else:
            for path in end:
                walk(path, failed, weight)

    (start,) = root.iter("initial-state")
    for state in itertools.product((False, True), repeat=len(q)):
        weight = Fraction(1)
        for p, fails in zip(q.values(), state):
            weight *= p if fails else 1 - p
        walk(start, {e for e, fails in zip(q, state) if fails}, weight)
    return out


# -- writing ------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_written_document_walked_by_hand_is_the_event_tree(kind):
    tree = KINDS[kind]
    given = walked(tree.to_open_psa(50.0))
    frequencies = tree.outcome_frequencies(50.0).frequencies
    assert len(given) == len(frequencies)
    assert sum(given.values()) == 1  # exactly: every state ends in one
    for p, outcome in zip(
        given.values(), dict.fromkeys(tree.sequences.values())
    ):
        expected = float(p * Fraction(str(tree.frequency)))
        assert frequencies[outcome] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("at", [None, 50.0])
def test_an_event_tree_reads_back_as_it_was_written(kind, at):
    tree = KINDS[kind]
    again = EventTree.from_open_psa(tree.to_open_psa(at))
    assert again.frequency == tree.frequency
    assert list(again.headings) == list(tree.headings)
    for name, model in tree.headings.items():
        assert isinstance(again.headings[name], type(model))
        if not isinstance(model, FaultTree):
            assert again.headings[name] == model
    assert again.shared_events == tree.shared_events
    assert again.consequences == tree.consequences
    named = list(tree.sequences.values()) != list(tree.sequences)
    if named:
        assert set(again.sequences.values()) == set(tree.sequences.values())
    else:
        assert list(again.sequences) == list(tree.sequences)
        assert list(again.sequences.values()) == [
            f"S{i}" for i in range(1, len(tree.sequences) + 1)
        ]
    before = tree.outcome_frequencies(50.0).frequencies
    after = again.outcome_frequencies(50.0).frequencies
    if not named:
        before = dict(zip(after, before.values()))
    assert after == pytest.approx(before, rel=1e-14, abs=0.0)


def test_what_each_heading_collects_and_the_events_written_once():
    root = ElementTree.fromstring(shared_tree().to_open_psa(name="LOCA"))
    (tree,) = root.iter("define-event-tree")
    (initiating,) = root.iter("define-initiating-event")
    assert tree.get("name") == initiating.get("event-tree") == "LOCA"
    events = [e.get("name") for e in root.iter("define-basic-event")]
    assert sorted(events) == sorted(set(events))  # the power supply once
    for asked in root.iter("fork"):
        good, bad = asked
        assert (good.get("state"), bad.get("state")) == ("success", "failure")
        (negated,) = good.find("collect-formula")
        (top,) = bad.find("collect-formula")
        assert negated.tag == "not"
        assert [(e.tag, e.attrib) for e in negated] == [(top.tag, top.attrib)]


def test_a_path_that_skips_a_heading_others_ask():
    # The alarm matters only where the relief fails, but is asked first: the
    # path that does not ask it is written on both branches of its fork.
    tree = EventTree(
        0.5,
        [("alarm", 0.1), ("relief", 0.2)],
        {
            (None, "success"): "safe",
            ("success", "failure"): "warned",
            ("failure", "failure"): "surprise",
        },
    )
    text = tree.to_open_psa()
    expected = {
        "safe": Fraction(8, 10),
        "warned": Fraction(9, 10) * Fraction(2, 10),
        "surprise": Fraction(1, 10) * Fraction(2, 10),
    }
    assert walked(text) == expected
    again = EventTree.from_open_psa(text)
    assert len(again.sequences) == 4
    assert again.outcome_frequencies().frequencies == pytest.approx(
        {outcome: 0.5 * float(p) for outcome, p in expected.items()},
        rel=1e-14,
    )


def test_an_event_named_for_its_heading_that_another_heading_has():
    # The alarm is a tree of one event, which the operator needs too: read
    # back it is still that event, not a probability of the heading's own.
    tree = EventTree(
        1.0,
        [
            ("alarm", FaultTree({"none": ("or", ["alarm"])}, {"alarm": 0.1})),
            (
                "operator",
                FaultTree(
                    {"no action": ("or", ["alarm", "slip"])},
                    {"alarm": 0.1, "slip": 0.05},
                ),
            ),
        ],
    )
    again = EventTree.from_open_psa(tree.to_open_psa())
    assert again.shared_events == {"alarm"}
    assert list(again.outcome_frequencies().frequencies.values()) == (
        pytest.approx([0.9 * 0.95, 0.9 * 0.05, 0.0, 0.1], rel=1e-14, abs=1e-18)
    )


def test_a_life_named_for_its_heading_stays_a_life():
    life = FaultTree({"no pump": ("or", ["pump"])}, {"pump": E([0.01])})
    tree = EventTree(1.0, [("pump", life)])
    again = EventTree.from_open_psa(tree.to_open_psa())
    assert list(again.outcome_frequencies(30.0).frequencies.values()) == (
        pytest.approx([np.exp(-0.3), -np.expm1(-0.3)], rel=1e-14)
    )


def test_names_that_are_not_identifiers_come_back():
    shared = {"bus #1 & bus #2": 0.02}
    tree = EventTree(
        0.3,
        [
            ("fire water <main>", 0.1),
            (
                "2nd pump",
                FaultTree(
                    {"top": ("or", ["seal", "bus #1 & bus #2"])},
                    {"seal": 0.05, **shared},
                ),
            ),
            (
                "3rd pump",
                FaultTree(
                    {"top": ("or", ["seal 3", "bus #1 & bus #2"])},
                    {"seal 3": 0.04, **shared},
                ),
            ),
        ],
        {
            ("success", None, None): "no loss",
            ("failure", "success", None): "a loss, small",
            ("failure", "failure", None): "a loss, large",
        },
        {"a loss, large": {"cost, $": 2e6, "days lost": 30.0}},
    )
    again = EventTree.from_open_psa(tree.to_open_psa())
    assert again.headings["fire water <main>"] == 0.1
    # The third pump is never asked, so no fork of the document asks it.
    assert list(again.headings) == ["fire water <main>", "2nd pump"]
    assert again.headings["2nd pump"].events == {"seal": 0.05, **shared}
    assert again.outcome_frequencies().frequencies == pytest.approx(
        tree.outcome_frequencies().frequencies, rel=1e-14
    )
    assert again.consequences == tree.consequences


def test_events_the_format_has_not_need_a_time():
    life = surv.LogNormal.from_params([3.0, 1.0])
    tree = EventTree(
        1.0, [("pump", FaultTree({"t": ("or", ["p"])}, {"p": life}))]
    )
    with pytest.raises(
        NotImplementedError, match="event 'p' has no Open-PSA.*pass t"
    ):
        tree.to_open_psa()
    again = EventTree.from_open_psa(tree.to_open_psa(20.0))
    assert again.headings["pump"].events["p"] == pytest.approx(
        float(life.ff(20.0)), rel=1e-15
    )
    with pytest.raises(ValueError, match="to_open_psa takes one time t"):
        tree.to_open_psa([1.0, 2.0])


# -- reading ------------------------------------------------------------------


def test_the_format_s_own_example_by_hand():
    # The MEF's event tree (its figure 7.2): F asked first, G where F
    # fails, H on the branch both successes go on to. H is collected on the
    # last fork too, where the format's text passes it by.
    f, g, h = 0.1, 0.2, 0.3
    text = document(
        asks(
            "F",
            event("f"),
            '<branch name="B1"/>',
            asks(
                "G",
                event("g"),
                '<branch name="B1"/>',
                asks("H", event("h"), "5", "6"),
            ),
        ),
        sequences="1256",
        inside='<define-branch name="B1">'
        + asks("H", event("h"), "1", "2")
        + "</define-branch>",
        rest=data(f=f, g=g, h=h),
    )
    tree = EventTree.from_open_psa(text, initiator=0.5)
    assert list(tree.headings) == ["F", "G", "H"]
    assert tree.sequences == {
        ("success", None, "success"): "1",
        ("success", None, "failure"): "2",
        ("failure", "success", "success"): "1",
        ("failure", "success", "failure"): "2",
        ("failure", "failure", "success"): "5",
        ("failure", "failure", "failure"): "6",
    }
    on = 1 - f * g  # the chance of reaching the branch B1
    expected = {
        "1": 0.5 * on * (1 - h),
        "2": 0.5 * on * h,
        "5": 0.5 * f * g * (1 - h),
        "6": 0.5 * f * g * h,
    }
    assert tree.outcome_frequencies().frequencies == pytest.approx(
        expected, rel=1e-14
    )
    assert walked(text)["2"] == pytest.approx(Fraction(expected["2"]) * 2)


def test_a_fraction_that_depends_on_the_path_is_a_heading_each():
    # The operator acts at 0.9 with the alarm and at 0.4 without it.
    text = document(
        fork(
            "F",
            path(
                "success",
                factor(0.95),
                fork(
                    "G",
                    path("success", factor(0.9), "S"),
                    path("failure", factor(0.1), "T"),
                ),
            ),
            path(
                "failure",
                factor(0.05),
                fork(
                    "G",
                    path("success", factor(0.4), "S"),
                    path("failure", factor(0.6), "T"),
                ),
            ),
        ),
        functional="FG",
    )
    tree = EventTree.from_open_psa(text, initiator=1.0)
    assert tree.headings == {"F": 0.05, "G": 0.1, "G/2": 0.6}
    assert tree.sequences[("failure", None, "failure")] == "T"
    assert tree.outcome_frequencies().frequencies == pytest.approx(
        {"S": 0.95 * 0.9 + 0.05 * 0.4, "T": 0.95 * 0.1 + 0.05 * 0.6},
        rel=1e-14,
    )
    assert {k: float(p) for k, p in walked(text).items()} == pytest.approx(
        tree.outcome_frequencies().frequencies, rel=1e-14
    )


def test_a_second_heading_steps_over_a_name_that_is_taken():
    text = document(
        fork(
            "F",
            path(
                "success",
                factor(0.9),
                fork(
                    "G",
                    path("success", factor(0.8), "S"),
                    path("failure", factor(0.2), "T"),
                ),
            ),
            path(
                "failure",
                factor(0.1),
                fork(
                    "G",
                    path("success", factor(0.7), "S"),
                    path(
                        "failure",
                        factor(0.3),
                        fork(
                            "G/2",
                            path("success", factor(0.6), "S"),
                            path("failure", factor(0.4), "T"),
                        ),
                    ),
                ),
            ),
        ),
        functional=["F", "G", "G/2"],
    )
    tree = EventTree.from_open_psa(text, initiator=1.0)
    assert tree.headings == {"F": 0.1, "G": 0.2, "G/3": 0.3, "G/2": 0.4}


@pytest.mark.parametrize(
    "up, down, failure",
    [
        # The path with no <not> is the failure, whatever it is called.
        ("<not>{}</not>", "{}", "T"),
        ("{}", "<not>{}</not>", "S"),
        # A double negation is none.
        ("<not>{}</not>", "<not><not>{}</not></not>", "T"),
    ],
)
def test_the_failure_is_the_path_that_is_not_a_not(up, down, failure):
    text = document(
        fork(
            "F",
            path("up", formula(up.format(event("f"))), "S"),
            path("down", formula(down.format(event("f"))), "T"),
        ),
        rest=data(f=0.1),
    )
    tree = EventTree.from_open_psa(text, initiator=1.0)
    (success,) = {"S", "T"} - {failure}
    assert tree.sequences == {("success",): success, ("failure",): failure}
    assert tree.outcome_frequencies().frequencies == pytest.approx(
        {success: 0.9, failure: 0.1}, rel=1e-14
    )


def test_states_named_success_and_failure_say_which_is_which():
    # The gate is that the system works: its failure collects the <not>.
    text = document(
        fork(
            "F",
            path("Success", formula(event("works", "gate")), "S"),
            path(
                "Failure",
                formula(f"<not>{event('works', 'gate')}</not>"),
                "T",
            ),
        ),
        rest='<define-fault-tree name="ft"><define-gate name="works"><and>'
        f"{event('a')}{event('b')}</and></define-gate></define-fault-tree>"
        + data(a=0.9, b=0.8),
    )
    tree = EventTree.from_open_psa(text, initiator=1.0)
    assert tree.sequences == {("success",): "S", ("failure",): "T"}
    assert tree.outcome_frequencies().frequencies == pytest.approx(
        {"S": 0.72, "T": 0.28}, rel=1e-14
    )


@pytest.mark.parametrize("negative, plain", [("nand", "and"), ("nor", "or")])
def test_a_negative_gate_is_the_not_of_its_plain_one(negative, plain):
    both = event("a") + event("b")
    text = document(
        fork(
            "F",
            path("success", formula(f"<{negative}>{both}</{negative}>"), "S"),
            path("failure", formula(f"<{plain}>{both}</{plain}>"), "T"),
        ),
        rest=data(a=0.1, b=0.2),
    )
    fails = {"and": 0.02, "or": 0.28}[plain]
    tree = EventTree.from_open_psa(text, initiator=1.0)
    assert tree.outcome_frequencies().frequencies == pytest.approx(
        {"S": 1 - fails, "T": fails}, rel=1e-14
    )


def test_a_formula_on_a_path_is_a_gate_of_the_heading():
    # Two of three, at one fork; the same event at another is shared.
    voted = '<atleast min="2">' + "".join(map(event, "abc")) + "</atleast>"
    text = document(
        asks("F", voted, "S", asks("G", event("a"), "S", "T")),
        functional="FG",
        rest=data(a=0.1, b=0.2, c=0.3),
    )
    tree = EventTree.from_open_psa(text, initiator=1.0)
    assert tree.shared_events == {"a"}
    # Both fail: a, with b or c.
    expected = 0.1 * (1 - 0.8 * 0.7)
    assert tree.outcome_frequencies().frequencies["T"] == pytest.approx(
        expected, rel=1e-14
    )
    assert float(walked(text)["T"]) == pytest.approx(expected, rel=1e-14)


def test_a_functional_event_passed_by_is_not_asked():
    text = document(
        asks(
            "F",
            event("f"),
            fork("G", path("bypass", "", "S")),
            asks("G", event("g"), "S", "T"),
        ),
        functional="FG",
        rest=data(f=0.1, g=0.2),
    )
    tree = EventTree.from_open_psa(text, initiator=1.0)
    assert tree.sequences == {
        ("success", None): "S",
        ("failure", "success"): "S",
        ("failure", "failure"): "T",
    }


def test_a_sequence_that_goes_on_to_another_event_tree():
    # The first tree's S goes on to the second, which asks an event of the
    # first again: it is the one event, so it has not failed there.
    second = (
        '<define-event-tree name="late">'
        '<define-functional-event name="F"/>'
        '<define-sequence name="ok"/><define-sequence name="bad"/>'
        "<initial-state>"
        + asks("F", f"<or>{event('f')}{event('g')}</or>", "ok", "bad")
        + "</initial-state></define-event-tree>"
    )
    first = document(
        asks("F", event("f"), "S", "T"),
        functional="F",
        sequences="T",
        inside='<define-sequence name="S"><event-tree name="late"/>'
        "</define-sequence>",
        rest=second + data(f=0.1, g=0.2),
    )
    tree = EventTree.from_open_psa(first, "tree", initiator=1.0)
    assert list(tree.headings) == ["F", "F/2"]
    assert tree.sequences == {
        ("success", "success"): "ok",
        ("success", "failure"): "bad",
        ("failure", None): "T",
    }
    assert tree.outcome_frequencies().frequencies == pytest.approx(
        {"ok": 0.9 * 0.8, "bad": 0.9 * 0.2, "T": 0.1}, rel=1e-14
    )
    # The second on its own.
    late = EventTree.from_open_psa(first, "late", initiator=1.0)
    assert late.outcome_frequencies().frequencies == pytest.approx(
        {"ok": 0.72, "bad": 0.28}, rel=1e-14
    )


def test_private_names_are_each_fault_tree_s_own():
    # Two trees with a private gate and a private event of one name each,
    # and a public event of that name in the model data.
    def system(name, q):
        return (
            f'<define-fault-tree name="{name}">'
            '<define-gate name="top" role="private"><or>'
            f"{event('valve')}{event('power')}</or></define-gate>"
            '<define-basic-event name="valve" role="private">'
            f'<float value="{q}"/></define-basic-event>'
            f'<define-gate name="{name}-fails">{event("top", "gate")}'
            "</define-gate></define-fault-tree>"
        )

    text = document(
        asks(
            "F",
            event("A.top", "gate"),
            "S",
            asks(
                # by its path, though public; then an event by its path
                "G",
                event("B.B-fails", "gate"),
                "S",
                asks("H", event("A.valve"), "S", "T"),
            ),
        ),
        rest=system("A", 0.1) + system("B", 0.2) + data(valve=0.5, power=0.3),
    )
    tree = EventTree.from_open_psa(text, initiator=1.0)
    assert tree.events == {"A.valve": 0.1, "B.valve": 0.2, "power": 0.3}
    assert tree.shared_events == {"A.valve", "power"}
    # A's valve fails, and B: its valve or the power.
    assert tree.outcome_frequencies().frequencies["T"] == pytest.approx(
        0.1 * (1 - 0.8 * 0.7), rel=1e-14
    )


def test_an_expression_of_the_mission_time_needs_one():
    grows = '<div><system-mission-time/><float value="100"/></div>'
    text = document(
        fork(
            "F",
            path(
                "success",
                "<collect-expression><sub><float value='1'/>"
                f"{grows}</sub></collect-expression>",
                "S",
            ),
            path(
                "failure",
                f"<collect-expression>{grows}</collect-expression>",
                "T",
            ),
        )
    )
    with pytest.raises(ValueError, match="pass mission_time"):
        EventTree.from_open_psa(text, initiator=1.0)
    tree = EventTree.from_open_psa(text, mission_time=5.0, initiator=1.0)
    assert tree.headings == {"F": 0.05}


def test_a_success_factor_written_in_decimals():
    def tree(success, failure):
        return EventTree.from_open_psa(
            document(
                fork(
                    "F",
                    path("success", factor(success), "S"),
                    path("failure", factor(failure), "T"),
                )
            ),
            initiator=1.0,
        )

    # The failure's factor is the heading's; its success is 1 less it.
    assert tree("1.0", "1e-9").headings == {"F": 1e-9}
    assert tree("0.9999877", "1.23e-05").headings == {"F": 1.23e-5}
    # A rare success is not lost to a failure of 1.
    for success, failure in [
        ("1e-9", "1.0"),
        ("0.9", "0.2"),
        ("1.2", "-0.2"),
        ("nan", "0.5"),
    ]:
        with pytest.raises(ValueError, match="adding up to 1"):
            tree(success, failure)


def test_a_document_is_read_from_a_path_or_a_file(tmp_path):
    tree = shared_tree()
    text = tree.to_open_psa()
    file = tmp_path / "model.xml"
    file.write_text(text)
    expected = list(tree.outcome_frequencies().frequencies.values())
    for source in (text, file, str(file), io.StringIO(text)):
        again = EventTree.from_open_psa(source).outcome_frequencies()
        assert list(again.frequencies.values()) == pytest.approx(
            expected, rel=1e-14
        )


# -- the initiating event -----------------------------------------------------

ONE = document(asks("F", event("f"), "S", "T"), rest=data(f=0.1) + "{}")


def initiating(name, inside="", tree=' event-tree="tree"'):
    return (
        f'<define-initiating-event name="{name}"{tree}>{inside}'
        "</define-initiating-event>"
    )


@pytest.mark.parametrize(
    "rest, frequency",
    [
        (
            initiating("I", event("rate", "parameter"))
            + '<model-data><define-parameter name="rate">'
            '<mul><int value="3"/><float value="0.1"/></mul>'
            "</define-parameter></model-data>",
            0.3,
        ),
        (
            initiating("I", event("i")) + data(i=0.02),
            0.02,
        ),
        # Of no event tree by name: the document's.
        (initiating("I", event("i"), "") + data(i=0.04), 0.04),
    ],
)
def test_the_frequency_of_the_initiating_event(rest, frequency):
    tree = EventTree.from_open_psa(ONE.format(rest))
    assert tree.frequency == pytest.approx(frequency, rel=1e-15)


def test_one_of_several_initiating_events():
    rest = (
        initiating("small", event("s"))
        + initiating("large", event("l"))
        + initiating("other", event("l"), ' event-tree="another"')
        + data(s=0.01, l=0.001)
    )
    text = ONE.format(rest)
    with pytest.raises(ValueError, match=r"\['small', 'large'\]: name the"):
        EventTree.from_open_psa(text)
    tree = EventTree.from_open_psa(text, initiator="large")
    assert tree.frequency == 0.001
    with pytest.raises(ValueError, match="no initiating event 'medium'"):
        EventTree.from_open_psa(text, initiator="medium")
    with pytest.raises(ValueError, match="'other' for event tree 'tree'"):
        EventTree.from_open_psa(text, initiator="other")


def test_a_frequency_given_takes_the_place_of_the_document_s():
    text = ONE.format(initiating("I", event("i")) + data(i=0.02))
    assert EventTree.from_open_psa(text, initiator=0.5).frequency == 0.5
    grid = FaultTree(
        {"trip": ("or", ["grid"])},
        {"grid": {"reliability": E([0.01]), "repairability": E([0.5])}},
    )
    tree = EventTree.from_open_psa(text, initiator=grid)
    assert tree.initiator is grid
    assert tree.frequency == pytest.approx(0.01 * 0.5 / 0.51, rel=1e-12)


@pytest.mark.parametrize(
    "rest, error, match",
    [
        ("", ValueError, "no initiating event for event tree 'tree': give"),
        (initiating("I"), ValueError, "'I' has no frequency"),
        (
            initiating("I", event("g", "gate")),
            NotImplementedError,
            r"'I' is given as \['gate'\], which is not read.*FaultTree",
        ),
        (
            initiating("I", event("none")),
            ValueError,
            "basic event 'none', which the document does not define",
        ),
        (
            initiating("I", event("i"))
            + '<model-data><define-basic-event name="i"><exponential>'
            '<float value="0.1"/><system-mission-time/></exponential>'
            "</define-basic-event></model-data>",
            NotImplementedError,
            "'i', whose probability grows with the mission time",
        ),
        (
            initiating("I", event("p", "parameter")),
            ValueError,
            "uses the parameter 'p', which the document does not define",
        ),
    ],
)
def test_an_initiating_event_with_no_frequency_to_read(rest, error, match):
    with pytest.raises(error, match=match):
        EventTree.from_open_psa(ONE.format(rest))
    assert EventTree.from_open_psa(ONE.format(rest), initiator=2.0)


# -- consequences -------------------------------------------------------------


def test_consequences_are_attributes_of_the_sequences():
    def with_attributes(attributes):
        return document(
            asks("F", event("f"), "S", "T"),
            sequences="S",
            inside='<define-sequence name="T"><attributes>'
            f"{attributes}</attributes></define-sequence>",
            rest=data(f=0.1),
        )

    def consequences(attributes):
        text = with_attributes(attributes)
        return EventTree.from_open_psa(text, initiator=1.0).consequences

    cost = '<attribute name="consequence{}" value="{}"{}/>'
    assert consequences(cost.format("", 7, "")) == {"T": 7.0}
    assert consequences(
        cost.format("", 7, ' type="deaths"')
        + cost.format("-2", "1e6", ' type="cost, $"')
    ) == {"T": {"deaths": 7.0, "cost, $": 1e6}}
    # Another tool's words, and its other attributes, are not a number.
    assert (
        consequences(
            cost.format("", "core damage", "")
            + '<attribute name="colour" value="3"/>'
        )
        == {}
    )


# -- what is refused ----------------------------------------------------------

F_ASKED = asks("F", event("f"), "S", "T")
SET = '<bool value="true"/>'


def on_a_path(instruction):
    return document(
        fork(
            "F",
            path("success", instruction, "S"),
            path("failure", formula(event("f")), "T"),
        ),
        rest=data(f=0.1),
    )


def in_the_document(element):
    return document(F_ASKED, rest=data(f=0.1) + element)


REFUSED = {
    **{
        name: on_a_path(f'<{name} name="x">{SET}</{name}>')
        for name in (
            "set-gate",
            "set-house-event",
            "set-basic-event",
            "set-parameter",
            "if",
            "block",
            "rule",
        )
    },
    **{
        name: in_the_document(f'<{name} name="x"/>')
        for name in (
            "define-rule",
            "define-initiating-event-group",
            "define-consequence",
            "define-consequence-group",
            "define-alignment",
            "define-substitution",
        )
    },
}


def test_every_refused_element_is_tried():
    assert set(REFUSED) == set(_REFUSED)


@pytest.mark.parametrize("element", sorted(REFUSED))
def test_what_is_not_read_is_refused_by_name(element):
    with pytest.raises(
        NotImplementedError, match=f"<{element}> is not read: "
    ):
        EventTree.from_open_psa(REFUSED[element], initiator=1.0)


@pytest.mark.parametrize(
    "initial, match",
    [
        # The success branch that ignores the heading, as some tools write.
        (
            fork(
                "F",
                path("success", "", "S"),
                path("failure", formula(event("f")), "T"),
            ),
            r"collects nothing on its path\(s\) \['success'\]",
        ),
        (
            fork("F", path("success", "", "S"), path("failure", "", "T")),
            r"collects nothing on its path\(s\) \['success', 'failure'\]",
        ),
        (
            fork("F", *(path(x, factor(0.3), "S") for x in "abc")),
            r"has 3 path\(s\).*forks of two paths",
        ),
        (
            fork("F", path("failure", formula(event("f")), "T")),
            r"has 1 path\(s\)",
        ),
        (
            fork(
                "F",
                path("success", formula(f"<not>{event('g')}</not>"), "S"),
                path("failure", formula(event("f")), "T"),
            ),
            "not one another's complement",
        ),
        (
            fork(
                "F",
                path("success", factor(0.9), "S"),
                path("failure", formula(event("f")), "T"),
            ),
            "not one another's complement",
        ),
        (
            fork(
                "F",
                path("yes", factor(0.9), "S"),
                path("no", factor(0.1), "T"),
            ),
            "do not say which is the failure",
        ),
        (
            fork(
                "F",
                path("success", factor(0.5) + factor(0.6), "S"),
                path("failure", factor(0.7), "T"),
            ),
            r"collects 2 formula\(s\) or expression\(s\) in 2",
        ),
        (
            formula(event("g")) + F_ASKED,
            "initial state .* has a <collect-formula> before its fork",
        ),
    ],
)
def test_a_fork_that_is_no_heading_is_refused_saying_why(initial, match):
    text = document(initial, rest=data(f=0.1, g=0.2))
    with pytest.raises(NotImplementedError, match=match):
        EventTree.from_open_psa(text, initiator=1.0)


def test_a_sequence_that_does_something_is_refused():
    def ends(inside):
        return document(
            F_ASKED,
            sequences="S",
            inside=f'<define-sequence name="T">{inside}</define-sequence>',
            rest=data(f=0.1),
        )

    with pytest.raises(NotImplementedError, match="'T' has a <collect-exp"):
        EventTree.from_open_psa(ends(factor(0.5)), initiator=1.0)
    with pytest.raises(NotImplementedError, match="'T': <if> is not read"):
        EventTree.from_open_psa(ends("<if/>"), initiator=1.0)


@pytest.mark.parametrize(
    "text, match",
    [
        ("<opsa-mef/>", r"no event tree: read a fault tree with FaultTree\."),
        ("<opsa-mef><define-event-tree/></opsa-mef>", "has no name"),
        (
            '<opsa-mef><define-event-tree name="t"/></opsa-mef>',
            "'t' has no <initial-state>",
        ),
        (document(""), "must end in a <fork>, a <sequence> or a <branch>"),
        (
            document('<sequence name="S"/>'),
            "'tree' has no <fork>: .* Give the event tree a fork",
        ),
        (document("<fork/>", functional=""), "no functional event of event"),
        (
            document(fork("F", path("success", factor(1), "<x/>"))),
            "must end in a <fork>",
        ),
        (document(fork("F", "<x/>")), "has a <x>, where MEF has its <path>"),
        (
            document(fork("F", path("success", "<x/>", "S"))),
            "has a <x>, which does not belong there",
        ),
        (document(asks("F", event("f"), "S", "U")), "sequence 'U', which the"),
        (
            document(asks("F", event("f"), "S", '<branch name="B"/>')),
            r"the branch 'B', which event tree 'tree' does not define",
        ),
        (
            document(F_ASKED, inside='<define-sequence name="S"/>'),
            "The sequence 'S' is defined twice",
        ),
        (document(F_ASKED, inside="<x/>"), "element <x>, which is not MEF"),
        (document(F_ASKED), "'F' has the input <basic-event name='f'>"),
        (
            document(asks("F", event("f"), "S", F_ASKED), rest=data(f=0.1)),
            "'F' is asked twice on one way",
        ),
        (
            document(
                asks("F", event("f"), "S", '<branch name="B"/>'),
                inside='<define-branch name="B"><branch name="B"/>'
                "</define-branch>",
                rest=data(f=0.1),
            ),
            r"round in a loop, branch 'B' of 'tree' -> branch 'B' of 'tree'",
        ),
        (
            document(
                asks("F", event("f"), "S", "U"),
                inside='<define-sequence name="U"><event-tree name="tree"/>'
                "</define-sequence>",
                rest=data(f=0.1),
            ),
            "round in a loop, event tree 'tree' -> event tree 'tree'",
        ),
        (
            document(
                asks("F", event("f"), "S", "U"),
                inside='<define-sequence name="U"><event-tree name="none"/>'
                "</define-sequence>",
                rest=data(f=0.1),
            ),
            "the event tree 'none', which the document does not define",
        ),
        (
            "<!DOCTYPE opsa-mef [<!ENTITY a 'a'>]>" + document(F_ASKED),
            "declares a document type",
        ),
    ],
)
def test_a_bad_document_is_refused_with_the_fix(text, match):
    with pytest.raises(ValueError, match=match):
        EventTree.from_open_psa(text, initiator=1.0)


def test_the_event_tree_to_read():
    two = document(F_ASKED, rest=data(f=0.1)).replace(
        "</opsa-mef>",
        '<define-event-tree name="second"><define-functional-event '
        'name="F"/><define-sequence name="U"/><define-sequence name="V"/>'
        f"<initial-state>{asks('F', event('f'), 'U', 'V')}</initial-state>"
        "</define-event-tree></opsa-mef>",
    )
    with pytest.raises(ValueError, match=r"2 event trees, \['tree', 'sec"):
        EventTree.from_open_psa(two, initiator=1.0)
    tree = EventTree.from_open_psa(two, tree="second", initiator=1.0)
    assert set(tree.sequences.values()) == {"U", "V"}
    # A cost of the second's V is no outcome's of the first.
    priced = two.replace(
        '<define-sequence name="V"/>',
        '<define-sequence name="V"><attributes><attribute '
        'name="consequence" value="4"/></attributes></define-sequence>',
    )
    for name, costs in ("tree", {}), ("second", {"V": 4.0}):
        tree = EventTree.from_open_psa(priced, tree=name, initiator=1.0)
        assert tree.consequences == costs
    with pytest.raises(ValueError, match="has no event tree 'third'"):
        EventTree.from_open_psa(two, tree="third", initiator=1.0)
    with pytest.raises(TypeError, match="tree must be an event tree's name"):
        EventTree.from_open_psa(two, tree=2, initiator=1.0)
    with pytest.raises(ValueError, match="mission_time must be a finite"):
        EventTree.from_open_psa(two, "tree", -1.0, initiator=1.0)


def test_a_fault_tree_s_reader_names_the_event_tree_s():
    with pytest.raises(
        NotImplementedError,
        match=r"<define-event-tree> is not read.*EventTree\.from_open_psa",
    ):
        FaultTree.from_open_psa(
            document(F_ASKED).replace(
                "<opsa-mef>", "<opsa-mef>" + '<define-fault-tree name="a"/>'
            )
        )


def test_a_model_s_common_causes_are_refused_by_the_event_tree():
    group = (
        '<define-CCF-group name="g" model="beta-factor"><members>'
        + "".join(map(event, "ab"))
        + '</members><distribution><float value="0.1"/></distribution>'
        '<factor><float value="0.2"/></factor></define-CCF-group>'
    )
    text = document(
        asks("F", f"<and>{event('a')}{event('b')}</and>", "S", "T"),
        rest=group,
    )
    with pytest.raises(NotImplementedError, match="common-cause groups"):
        EventTree.from_open_psa(text, initiator=1.0)


def test_values_at_every_time_of_a_model_read():
    # A life in the document stays a life: its values over time are read.
    tree = KINDS["lifetime models"]
    again = EventTree.from_open_psa(tree.to_open_psa())
    times = np.array([5.0, 50.0, 200.0])
    before = tree.sequence_frequencies(times).frequencies
    after = again.sequence_frequencies(times).frequencies
    for path_, values in before.items():
        np.testing.assert_allclose(after[path_], values, rtol=1e-14, atol=0)
