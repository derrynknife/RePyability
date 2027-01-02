"""Components that need others to work (`FunctionalDependency`): the rules by
hand, with lives of fixed lengths; the structure against every state of the
parts; the exact values against published ones and against the states of
random small plants followed one by one (``tied.Plant``, whose rules are
written out there from the guide's words); the simulation of general lives
against the same; and what refuses."""

import itertools
import json
import math
from dataclasses import replace

import networkx as nx
import numpy as np
import pytest
import surpyval as surv

from repyability import (
    RBD,
    CCFGroup,
    FaultTree,
    FunctionalDependency,
    MarkovComponent,
    MissionPhase,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import _timeline_runs
from repyability.rbd.dependencies import Ties
from repyability.tests.accuracy import chains, tied
from repyability.tests.accuracy.tied import (
    Need,
    Part,
    Plant,
    draw,
    generalised,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params
FIXED = surv.ExactEventTime.from_params
EFFECTS = ("stops", "fails", "runs")
PARALLEL = [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")]


def needs(trigger, dependents, effect="stops", k=None):
    return FunctionalDependency(trigger, dependents, effect, k)


# -- what is given ----------------------------------------------------------


@pytest.mark.parametrize(
    "given, message",
    [
        (("b", "pump"), r"not one name: give \['pump'\]"),
        (("b", 3), "dependents must be a collection"),
        (("b", []), "dependents names no component"),
        (([], ["p"]), "trigger names no component"),
        ((["b", "b"], ["p"]), "trigger names a component twice"),
        (("b", ["p", "p"]), "dependents names a component twice"),
        ((["b", "p"], ["p"]), "'p' is among both"),
        (("b", ["p"], "halts"), "effect must be 'stops', 'fails' or 'runs'"),
        ((["b", "c"], ["p"], "stops", 3), "whole number from 1 to 2"),
        (("b", ["p"], "stops", 0), "whole number from 1 to 1"),
        ((["b", "c"], ["p"], "stops", True), "whole number from 1 to 2"),
    ],
)
def test_a_dependency_is_checked_where_it_is_given(given, message):
    with pytest.raises(ValueError, match=message):
        FunctionalDependency(*given)


def test_a_dependency_reads_as_it_was_given():
    one = needs(("board", 1), ["p"])
    assert one.triggers == (("board", 1),) and one.k == 1
    assert repr(one) == (
        "FunctionalDependency(trigger=('board', 1), dependents=['p'], "
        "effect='stops')"
    )
    assert repr(needs(["x", "y"], ("p", "q"), "runs", 1)) == (
        "FunctionalDependency(trigger=['x', 'y'], dependents=['p', 'q'], "
        "effect='runs', k=1)"
    )


UNIT = {"reliability": E([0.01]), "repairability": E([0.1])}


def pair(dependencies, a=UNIT, b=UNIT, **more):
    """a and b in parallel, on a supply that is not drawn."""
    return RepairableRBD(
        PARALLEL,
        {"a": a, "b": b, "s": more.pop("s", UNIT)},
        dependencies=dependencies,
        **more,
    )


@pytest.mark.parametrize(
    "dependencies, more, message",
    [
        ("s", {}, "must be a FunctionalDependency, a Cascade or a list"),
        ([("s", ["a"])], {}, "must hold FunctionalDependency and Cascade obj"),
        ([needs("s", ["a", "x"])], {}, "'x' is not a component"),
        (
            [needs("s", ["a"])],
            {"capacity": {"s": 5.0}},
            "'s' has a capacity, which would limit",
        ),
        (
            [needs("s", ["a"])],
            {"a": {**UNIT, "preventive": {"interval": 50.0}}},
            r"'a' has scheduled maintenance.*effect='runs'",
        ),
        (
            [needs("s", ["a"], "fails")],
            {"a": {**UNIT, "inspection": {"interval": 50.0}}},
            "'a' has hidden failures and tests",
        ),
        (
            [needs("s", ["a"])],
            {"a": {**UNIT, "standby": {"units": 2}}},
            "'a' is a standby group",
        ),
        (
            [needs("s", ["a"])],
            {"a": RepairableRBD([("i", "x"), ("x", "o")], {"x": UNIT})},
            "'a' is a nested RBD",
        ),
        (
            [needs("s", ["a"])],
            {"ccf_groups": [CCFGroup(["a", "b"], Shocks(0.01))]},
            "'a' is in a common-cause group",
        ),
    ],
)
def test_a_repairable_diagram_s_dependencies_are_checked(
    dependencies, more, message
):
    with pytest.raises(ValueError, match=message):
        pair(dependencies, **more)
    if "effect='runs'" in message:
        running = [needs("s", ["a"], "runs")]
        assert pair(running, **more).dependencies == running


def test_a_diagram_says_that_it_has_dependencies():
    assert "1 functional dependency(ies)" in repr(pair([needs("s", ["a"])]))


# -- the structure ----------------------------------------------------------


def test_a_fault_tree_s_dependency_gates_have_the_same_structure():
    """The memory of NASA's handbook (``chains.a_memory_and_its_interfaces``
    of the accuracy standard), here with the diagram's needs, the tree made
    of it and the tree drawn with ``fdep`` gates."""
    names = ["M1", "M2", "M3", "M4", "M5"]
    lives = {
        **dict.fromkeys(names, E([6e-5])),
        **dict.fromkeys(["I1", "I2"], E([5e-5])),
    }
    rbd = NonRepairableRBD(
        [("in", m) for m in names] + [(m, "out") for m in names],
        lives,
        k={"out": 3},
        dependencies=[
            needs("I1", ["M1", "M2"]),
            needs("I2", ["M4", "M5"]),
            needs(["I1", "I2"], ["M3"], k=1),
        ],
    )
    tree = FaultTree(
        {
            "top": ("vote", 3, names),
            "one": ("fdep", "I1", ["M1", "M2"]),
            "two": ("fdep", "I2", ["M4", "M5"]),
            "both": ("and", ["I1", "I2"]),
            "either": ("fdep", "both", ["M3"]),
        },
        lives,
        top="top",
    )
    right = pytest.approx(2.0403269213123675e-4, rel=1e-12)
    assert rbd.ff(100.0) == right
    assert tree.ff(100.0) == right
    assert FaultTree.from_rbd(rbd).ff(100.0) == right


@pytest.mark.parametrize("seed", range(12))
def test_the_structure_against_every_state(seed):
    """Which of a random plant's parts the system has, by every state of
    them: rings, votes among supplies and supplies of supplies."""
    rng = np.random.default_rng(seed)
    plant = draw(rng)
    q = dict(zip(plant.names, rng.uniform(0.01, 0.9, len(plant.names))))
    rbd = NonRepairableRBD(
        plant.edges,
        {
            **{n: surv.FixedEventProbability.from_params(q[n]) for n in q},
            **dict.fromkeys(plant.votes, PerfectReliability),
        },
        k=plant.votes or None,
        input_node="in",
        output_node="out",
        dependencies=[
            needs(list(d.triggers), d.dependents, d.effect, d.k)
            for d in plant.needs
        ],
    )

    def down(held=()):
        """P(the system is down), with some held up or down."""
        free = [n for n in plant.names if n not in dict(held)]
        total = 0.0
        for states in itertools.product([False, True], repeat=len(free)):
            up = {**dict(zip(free, states)), **dict(held)}
            if not plant.works(frozenset(n for n in up if up[n])):
                total += math.prod(1 - q[n] if up[n] else q[n] for n in free)
        return total

    assert rbd.ff() == pytest.approx(down(), rel=1e-12)
    for name in plant.names:
        assert rbd.birnbaum_importance(1.0)[name] == pytest.approx(
            down([(name, False)]) - down([(name, True)]), rel=1e-9, abs=1e-14
        )
    # Told by the names given alone.
    assert {frozenset(c) for c in rbd.get_min_cut_sets()} == set(
        plant.cut_sets()
    )
    repairable = plant.rbd()
    assert {frozenset(c) for c in repairable.get_min_cut_sets()} == set(
        plant.cut_sets()
    )


def test_what_a_repeated_component_needs_it_needs_everywhere():
    """a drawn in two places, on a supply drawn once: two of three
    lines."""
    edges = [("in", "a"), ("in", "b"), ("b", "a again"), ("in", "c")]
    edges += [("a", "v"), ("a again", "v"), ("c", "v"), ("v", "out")]
    q = {"a": 0.2, "b": 0.3, "c": 0.4, "s": 0.1}
    models = {
        n: surv.FixedEventProbability.from_params(p) for n, p in q.items()
    }
    models |= {"a again": "a", "v": PerfectReliability}
    given = dict(k={"v": 2}, dependencies=[needs("s", ["a"])])
    rbd = NonRepairableRBD(edges, models, **given)
    # a (with s) and one of b and c, as c alone makes one.
    works = (0.8 * 0.9) * (1 - 0.3 * 0.4)
    assert rbd.sf() == pytest.approx(works, rel=1e-14)
    with pytest.raises(ValueError, match="Name the component it repeats"):
        NonRepairableRBD(
            edges, models, k={"v": 2}, dependencies=[needs("s", ["a again"])]
        )


# -- the rules, by hand -----------------------------------------------------


def test_those_that_fail_at_one_instant_fail_in_the_diagram_s_order():
    # d fails: b and c with it, and a, which needs b, out with d as well.
    ties = Ties(
        "abcd", [needs("d", ["b", "c"], "fails"), needs("b", ["a"], "fails")]
    )
    assert ties.struck([3], [False] * 4) == [3, 0, 1, 2]
    assert ties.struck([3], [False, False, True, False]) == [3, 0, 1]
    # b and d struck at once: a is due after b, before c and d.
    assert ties.struck([3, 1], [False] * 4) == [1, 0, 3, 2]
    # Through one that is out and not down: s supplies d, which a fails
    # with.
    ties = Ties("ads", [needs("s", ["d"], "runs"), needs("d", ["a"], "fails")])
    assert ties.struck([2], [False] * 3) == [2, 0]
    assert ties.out([False, False, True]) == [True] * 3
    # Either of two will do: a fails with the second of them to go.
    ties = Ties("abc", [needs(["b", "c"], ["a"], "fails", 1)])
    assert ties.struck([1], [False] * 3) == [1]
    assert ties.struck([1], [False, False, True]) == [1, 0]
    assert ties.struck([2, 1], [False] * 3) == [1, 2, 0]
    # One that stood still already is not struck.
    ties = Ties("abc", [needs("b", ["a"]), needs("c", ["a"], "fails")])
    assert ties.struck([2], [False, True, False]) == [2]
    assert ties.struck([2], [False] * 3) == [2, 0]
    # Each other's: the second is out with the first, and fails with it.
    ties = Ties("ab", [needs("a", ["b"], "fails"), needs("b", ["a"], "fails")])
    assert ties.struck([0], [False] * 2) == [0, 1]
    assert ties.speeds(ties.out([True, False])) == [0.0, 0.0]


def fixed(life, repair, **more):
    """A unit whose lives and repairs last just so long."""
    repair = FIXED(repair) if repair else "instant"
    return {"reliability": FIXED(life), "repairability": repair, **more}


def on_board(effect, pump=(100.0, 5.0), board=(60.0, 10.0), **more):
    """A pump that needs a board, not drawn."""
    pump = pump if isinstance(pump, dict) else fixed(*pump)
    board = fixed(*board) if isinstance(board, tuple) else board
    return RepairableRBD(
        [("in", "pump"), ("pump", "out")],
        {"pump": pump, "board": board},
        dependencies=[needs("board", ["pump"], effect)],
        **more,
    )


def changes(rbd, end=300.0, **more):
    """When the pump, the board and the system change state."""
    run = rbd.simulate_timelines(end, mc_samples=1, seed=1, **more)
    parts = [run.components["pump"], run.components["board"], run.system]
    return [part[0].changes.round(9).tolist() for part in parts]


def stepped(rbd, end=300.0, **more):
    """When the system changes state, stepping event by event."""
    rbd.initialize_event_queue(end, **more)
    out, was = [], None
    while True:
        t, up = rbd.next_event()
        if t >= end:
            return out
        assert up is not was
        out.append(round(float(t), 9))
        was = up


BOARD = [60, 70, 130, 140, 200, 210, 270, 280]


@pytest.mark.parametrize(
    "effect, given, pump, system",
    [
        # The pump runs on: 100 h of its own from each repair.
        (
            "runs",
            {},
            [100, 105, 205, 210],
            [60, 70, 100, 105, 130, 140, 200, 210, 270, 280],
        ),
        # Standing still from 60 to 70, it has run 100 h at 110; then from
        # 115, less the board's 130 to 140 and 200 to 210, at 235.
        (
            "stops",
            {},
            [110, 115, 235, 240],
            [60, 70, 110, 115, 130, 140, 200, 210, 235, 240, 270, 280],
        ),
        # Failing with the board, and repaired before it: it waits.
        ("fails", {}, [60, 65, 130, 135, 200, 205, 270, 275], BOARD),
        # Both due at 60: the pump's own failure is taken, whatever the
        # board's does to it.
        (
            "stops",
            {"pump": (60.0, 5.0)},
            [60, 65, 130, 135, 200, 205, 270, 275],
            BOARD,
        ),
        # A repair of 20 h outlasts the board's.
        (
            "fails",
            {"pump": (100.0, 20.0)},
            [60, 80, 130, 150, 200, 220, 270, 290],
            [60, 80, 130, 150, 200, 220, 270, 290],
        ),
        # Repaired in no time while the board is down, it waits as new; and
        # so it is out for as long as the board is.
        (
            "fails",
            {"pump": (100.0, 0.0)},
            [60, 60, 130, 130, 200, 200, 270, 270],
            BOARD,
        ),
        # One crew takes the board first; the pump waits for it.
        (
            "fails",
            {"repair_crews": 1},
            [60, 75, 130, 145, 200, 215, 270, 285],
            [60, 75, 130, 145, 200, 215, 270, 285],
        ),
        # 3 h pass before the pump's repair starts.
        (
            "stops",
            {"pump": fixed(100.0, 5.0, repair_delay=FIXED(3.0))},
            [110, 118, 238, 246],
            [60, 70, 110, 118, 130, 140, 200, 210, 238, 246, 270, 280],
        ),
    ],
)
def test_a_pump_and_its_board_by_hand(effect, given, pump, system):
    rbd = on_board(effect, **given)
    assert changes(rbd) == [pump, BOARD, system]
    assert stepped(rbd) == system


@pytest.mark.parametrize(
    "effect, state, pump, system",
    [
        # The pump has run 10 h by 10, 20 by 24 and its 30 as the board
        # fails at 46.
        ("stops", {}, [46], [10, 14, 24, 36, 46]),
        # Its 5 h of work: 10 to 15, and from 8 the next day to 13.
        ("fails", {}, [10, 15, 24, 37, 46], [10, 15, 24, 37, 46]),
        ("runs", {}, [30, 37], [10, 14, 24, 37, 46]),
        # In a repair that no crew is on until 8: up at 13, it waits for
        # the board to 14.
        ("stops", {"pump": False}, [13], [14, 24, 36, 46]),
        ("fails", {"pump": False}, [13, 24, 37, 46], [14, 24, 37, 46]),
    ],
)
def test_crews_that_work_from_8_to_16(effect, state, pump, system):
    """The board fails after 10 h and is 4 h of work: down from 10 to 14,
    and from 24 to 36, as nobody works at midnight."""
    rbd = on_board(
        effect,
        (30.0, 5.0),
        (10.0, 4.0),
        repair_crews=2,
        crew_hours={"period": 24.0, "on": [(8.0, 16.0)]},
    )
    state = {name: NodeState(alive=up) for name, up in state.items()}
    board = [10, 14, 24, 36, 46]
    assert changes(rbd, 60.0, state=state) == [pump, board, system]


def test_a_board_repaired_in_no_time():
    """It is down for an instant: a pump that stops does not notice, and
    one that fails with it fails."""
    given = {"board": (60.0, 0.0)}
    own = [60, 60, 120, 120, 180, 180, 240, 240]
    assert changes(on_board("stops", **given))[0] == [100, 105, 205, 210]
    pump = [60, 65, 120, 125, 180, 185, 240, 245]
    assert changes(on_board("fails", **given)) == [pump, own, pump]
    assert stepped(on_board("fails", **given)) == pump


@pytest.mark.parametrize(
    "effect, state, pump, board",
    [
        # The board fails first after 10 h, the pump then 40 h old.
        (
            "stops",
            {"pump": 30.0, "board": 50.0},
            [80, 85, 200, 205],
            [10, 20, 80, 90, 150, 160, 220, 230, 290],
        ),
        (
            "fails",
            {"pump": 30.0, "board": 50.0},
            [10, 15, 80, 85, 150, 155, 220, 225, 290, 295],
            [10, 20, 80, 90, 150, 160, 220, 230, 290],
        ),
        # The board has 6 h of its repair to go: the pump stands still from
        # the start, and is not failed by it.
        (
            "fails",
            {"board": -4.0},
            [66, 71, 136, 141, 206, 211, 276, 281],
            [6, 66, 76, 136, 146, 206, 216, 276, 286],
        ),
        # The pump down too: repaired at 5, it waits as new to 10.
        (
            "stops",
            {"pump": 0.0, "board": -0.0},
            [5, 120, 125, 245, 250],
            [10, 70, 80, 140, 150, 210, 220, 280, 290],
        ),
    ],
)
def test_a_pump_and_its_board_from_a_state(effect, state, pump, board):
    """Ages at 0; a negative one, or 0, is a time in repair."""
    states = {
        node: (
            NodeState(age=age)
            if age > 0
            else NodeState(alive=False, down_for=-age)
        )
        for node, age in state.items()
    }
    found = changes(on_board(effect), state=states)
    assert found[:2] == [pump, board]
    assert stepped(on_board(effect), state=states) == found[2]


def test_a_board_held_up_or_down():
    held = changes(on_board("fails"), working_nodes=["board"])
    assert held == [[100, 105, 205, 210], [], [100, 105, 205, 210]]
    # Without it for good, the pump never runs.
    assert changes(on_board("stops"), broken_nodes=["board"]) == [[], [], []]


def test_planned_work_on_a_trigger_stops_a_dependent_and_fails_none():
    board = {
        **fixed(500.0, 10.0),
        "preventive": {
            "interval": 40.0,
            "policy": "block",
            "duration": FIXED(2.0),
        },
    }
    pump = [104, 109, 215, 220]  # (100 h run, less 2 in each 40)
    for effect in ("stops", "fails"):
        rbd = on_board(effect, board=board)
        assert changes(rbd)[0] == pump
        assert stepped(rbd)[:6] == [40, 42, 80, 82, 104, 109]


def test_a_dependent_of_a_board_whose_failure_is_found_by_a_test():
    """The board fails at 60, is found at 100, and is back at 110."""
    board = {**fixed(60.0, 10.0), "inspection": {"interval": 50.0}}
    down = [60, 110, 170, 210, 270]
    found = changes(on_board("stops", board=board))
    assert found[:2] == [[150, 155], down]
    found = changes(on_board("fails", board=board))
    assert found[:2] == [[60, 65, 170, 175, 270, 275], down]


def test_a_supply_that_is_a_nested_diagram_or_a_standby_pair():
    board = RepairableRBD([("i", "x"), ("x", "o")], {"x": fixed(60.0, 10.0)})
    nested = on_board("stops", board=board)
    assert changes(nested) == changes(on_board("stops"))
    assert stepped(nested) == stepped(on_board("stops"))
    # The spare board is switched in at 60 and fails at 120, the first back
    # at 260.
    pair = fixed(60.0, 200.0, standby={"units": 2})
    found = changes(on_board("fails", board=pair))
    assert found == [
        [100, 105, 120, 125],
        [120, 260],
        [100, 105, 120, 260],
    ]


def test_a_nested_diagram_with_dependencies_of_its_own():
    for effect in EFFECTS:
        outer = RepairableRBD(
            [("in", "pump"), ("pump", "out")], {"pump": on_board(effect)}
        )
        run = outer.simulate_timelines(300.0, mc_samples=1, seed=1)
        found = run.system[0].changes.tolist()
        assert found == changes(on_board(effect))[2]
        assert stepped(outer) == found


def test_a_shutdown_of_components_that_need_others():
    """A shut of 6 h each 80: what is in it ages on, but stands still for
    want of what is off line with it."""
    shut = {"period": 80.0, "duration": 6.0}

    def found(effect, **scope):
        rbd = on_board(effect, shutdowns={"shut": {**shut, **scope}})
        return changes(rbd)[0]

    # The board alone: off line as if it were down, and failing nothing.
    pump = [116, 121, 253, 258]
    assert found("stops", scope=["board"]) == pump
    failing = [60, 65, 130, 135, 200, 205, 270, 275]
    assert found("fails", scope=["board"]) == failing
    # The pump alone: it ages on, off line.
    pump = [80, 86, 110, 115, 160, 166, 235, 246]
    assert found("stops", scope=["pump"]) == pump
    # Everything: the pump does not age for want of the board.
    pump = [80, 86, 116, 121, 160, 166, 240, 246, 253, 258]
    assert found("stops") == pump
    with pytest.raises(ValueError, match="standing it still is not taken"):
        found("stops", idle_ageing=False)


def test_how_old_each_is_at_the_end():
    """What a salvage by age is worth: the hours that each life has run."""

    def ages(effect, end, state=None):
        kept = _timeline_runs.simulate(
            on_board(effect),
            end,
            1,
            1,
            None,
            None,
            False,
            "python",
            None,
            0,
            state,
            hidden=True,
            ages=True,
        )[2]
        return kept.round(9).tolist()[0]

    assert ages("stops", 75.0) == [65.0, 5.0]
    assert ages("stops", 120.0) == [5.0, 50.0]
    assert ages("stops", 150.0) == [25.0, 10.0]
    assert ages("runs", 75.0) == [75.0, 5.0]
    assert ages("fails", 75.0) == [5.0, 5.0]
    # Standing still, at the age it had.
    assert ages("stops", 65.0)[0] == 60.0
    start = {"pump": NodeState(age=30.0), "board": NodeState(age=50.0)}
    assert ages("stops", 15.0, start)[0] == 40.0
    assert ages("stops", 25.0, start) == [45.0, 5.0]


# -- exact values -----------------------------------------------------------

#: UC-181's pump and board, failures and repairs per hour.
PUMP, BOARDS = Part(1 / 1000, 1 / 50), Part(1 / 4000, 1 / 20)


@pytest.mark.parametrize(
    "effect, availability, a_year",
    [
        ("runs", 0.9476427386875148, 8760 / 1050),
        ("stops", 0.9478033561008516, 8.302757399443459),
        ("fails", 0.9398386220159706, 10.291232911074879),
    ],
)
def test_a_pump_and_its_board_in_the_long_run(effect, availability, a_year):
    """Worked by hand in the use case's notes: with ``s`` and ``r`` the
    board's rates, ``l`` and ``m`` the pump's, both are up for a share ``m
    A K / (l + m K)`` of the time where the pump stops, ``A = r / (r + s)``
    and ``K = 1 + s / (m + r)``."""
    rbd = Plant(
        [("in", "pump"), ("pump", "out")],
        {"pump": PUMP, "board": BOARDS},
        [Need(("board",), ("pump",), effect, 1)],
    ).rbd()
    assert rbd.mean_availability() == pytest.approx(availability, rel=1e-13)
    rate = rbd.node_action_rates()["pump"].corrective
    assert 8760.0 * rate == pytest.approx(a_year, rel=1e-6)


@pytest.mark.parametrize(
    "published",
    [chains.ten_that_stop_together, chains.a_memory_and_its_interfaces],
)
def test_the_published_examples_to_their_rounding(published):
    """The accuracy standard's, whose right values are closed forms."""
    for answer in published():
        check = answer.check()
        assert check.off < 1e-11, str(check)


def test_general_lives_that_stop_together_by_simulation():
    """Barlow and Proschan's equation for units that stop while another is
    down, ``1 / (1 + sum(MTTR / MTTF))``, holds for lives and repairs of
    any kind: here Weibull lives, lognormal repairs, over a window long
    enough."""
    lives = [W([500.0, 3.0]), W([800.0, 0.8]), E([1 / 700.0])]
    repairs = [surv.LogNormal.from_params([3.0, 0.8])] * 3
    rbd = RepairableRBD(
        [("in", 0), (0, 1), (1, 2), (2, "out")],
        {
            i: {"reliability": life, "repairability": repair}
            for i, (life, repair) in enumerate(zip(lives, repairs))
        },
        dependencies=[
            needs([j for j in range(3) if j != i], [i]) for i in range(3)
        ],
    )
    right = 1.0 / (
        1.0 + sum(r.mean() / life.mean() for life, r in zip(lives, repairs))
    )
    # Up to 40,000 h, but for the first 4,000, in which it settles.
    down = [
        rbd.simulate_timelines(end, mc_samples=100, seed=1).system.downtime
        for end in (4e3, 4e4)
    ]
    share = 1.0 - (down[1] - down[0]) / 3.6e4
    error = share.std(ddof=1) / math.sqrt(100)
    assert error < 0.003
    assert abs(share.mean() - right) < 4.0 * error


def compare(plant, end, down=(), given=None, **more):
    """Every exact result of a plant against its states followed one by
    one: the long run (but from a start with some ``down``), and to
    ``end``. The diagram, which it gives back, is drawn of the plant, or
    of the one ``given``, with ``more`` arguments."""
    rbd = (given or plant).rbd(
        tied.prices(plant), downtime_cost_rate=tied.AN_HOUR, **more
    )
    steps = [0, 50, 500]
    asked = [
        (1e-8, () if down else tied.long_run(plant, rbd)),
        (1e-6, tied.over_time(plant, rbd, steps, end / 500.0, down)),
    ]
    for within, answers in asked:
        for answer in answers:
            check = answer.check()
            assert not (check.refused or check.warned), str(check)
            assert check.off < within, str(check)
    return rbd


@pytest.mark.parametrize("seed", range(10))
def test_random_plants_against_their_states(seed):
    """Seeds with one crew, two, and one each."""
    rng = np.random.default_rng(seed)
    plant = draw(rng)
    fastest = max(part.fails for part in plant.parts.values())
    compare(plant, float(rng.uniform(0.5, 3.0)) / fastest)


@pytest.mark.parametrize("seed", [100, 101, 103, 104, 106, 107])
def test_random_plants_from_a_start(seed):
    rng = np.random.default_rng(seed)
    plant = draw(rng)
    fastest = max(part.fails for part in plant.parts.values())
    slow = [n for n in plant.names if plant.parts[n].mends < math.inf]
    down = (slow[int(rng.integers(len(slow)))],)
    compare(plant, float(rng.uniform(0.5, 3.0)) / fastest, down=down)


@pytest.mark.parametrize("seed, stages", [(0, 1), (1, 1), (2, 1), (3, 2)])
def test_random_plants_whose_crews_take_time_to_come(seed, stages):
    """A crew comes after ``stages`` stages, each at the rate at which it
    then mends: a repair of one stage more."""
    rng = np.random.default_rng(300 + seed)
    plant = draw(rng)
    plant.parts = {
        name: replace(part, mends=0.05, fails=min(part.fails, 0.05))
        for name, part in plant.parts.items()
    }
    plant = replace(plant, crews=plant.crews or len(plant.parts))
    slow = {
        name: replace(part, mending=1 + stages)
        for name, part in plant.parts.items()
    }
    compare(
        replace(plant, parts=slow),
        float(rng.uniform(20.0, 200.0)),
        given=plant,
        crew_delay=surv.Gamma.from_params([stages, 0.05]),
    )


@pytest.mark.parametrize("crews", [1, 2])
def test_shocks_that_strike_the_supplies_with_limited_crews(crews):
    """Two boards share a shock that fails them at once, each with the
    dependents it takes with it: the crews' queue takes them all, in the
    diagram's order."""
    parts = {
        "a": Part(1 / 300, 1 / 50),
        "p": Part(1 / 400, 1 / 60),
        "b": Part(1 / 200, 1 / 40),
        "q": Part(1 / 500, 1 / 30),
    }
    plant = Plant(
        PARALLEL,
        parts,
        [Need(("p",), ("a",), "fails", 1), Need(("q",), ("b",), "stops", 1)],
        crews=crews,
        shocks={("p", "q"): 1 / 250},
    )
    shocks = CCFGroup(["p", "q"], Shocks(1 / 250))
    rbd = compare(plant, 600.0, ccf_groups=[shocks])
    run = plant.chain().long_run()
    by = rbd.barlow_proschan_importance()
    assert by[("p", "q")] == pytest.approx(
        run[("system failures by", "p", "q")] / run["system failures"],
        rel=1e-9,
    )


def tied_plant(effect="stops", crews=None):
    """a or b, on one supply, and then c."""
    return Plant(
        [("in", "a"), ("in", "b"), ("a", "c"), ("b", "c"), ("c", "out")],
        {
            "a": Part(1 / 300, 1 / 30),
            "s": Part(1 / 900, 1 / 50),
            "b": Part(1 / 500, 1 / 20),
            "c": Part(1 / 2000, 1 / 25),
        },
        [Need(("s",), ("a", "b"), effect, 1)],
        crews=crews,
    )


@pytest.mark.parametrize("crews", [None, 1])
@pytest.mark.parametrize("effect", EFFECTS)
def test_the_capacity_and_the_money_of_a_tied_plant(effect, crews):
    plant = tied_plant(effect, crews)
    capacity = {"a": 60.0, "b": 50.0, "c": 80.0}
    chain = plant.chain()

    def carries(state):
        """The most that can flow through what the system has."""
        usable = plant.usable(plant.up(state))
        flow = nx.DiGraph()
        for n in capacity:
            carried = capacity[n] if n in usable else 0.0
            flow.add_edge((n, "in"), (n, "out"), capacity=carried)
        for one, other in plant.edges:
            flow.add_edge((one, "out"), (other, "in"))
        return nx.maximum_flow_value(flow, ("in", "out"), ("out", "in"))

    run, share = chain.long_run(), {}
    for state in chain.states:
        level = carries(state)
        share[level] = share.get(level, 0.0) + run[state]
    found = plant.rbd(capacity=capacity).capacity_distribution()
    assert dict(zip(found.levels, found.probabilities)) == pytest.approx(
        share, rel=1e-10
    )
    # Discounted, by Simpson's rule on the states followed.
    end, steps, rate = 700.0, 1000, 1e-3
    followed = chain.follow(list(range(steps + 1)), end / steps)
    weight = np.ones(steps + 1)
    weight[1:-1:2], weight[2:-1:2] = 4.0, 2.0
    weight *= end / steps / 3.0
    weight *= np.exp(-rate * np.arange(steps + 1) * end / steps)
    up = followed.probability(lambda s: plant.works(plant.up(s)))

    def fails(state):
        return sum(
            r * c.get(("failures", n), 0.0) * (100.0 if n == "a" else 0.0)
            for r, _, c in plant.moves(state)
            for n in plant.names
        )

    rbd = plant.rbd({"a": {"repair_cost": 100.0}}, downtime_cost_rate=40.0)
    npv = rbd.expected_npv(end, discount_rate=rate, value_rate=500.0)
    assert npv.value == pytest.approx(weight @ up * 500.0, rel=1e-8)
    assert npv.cost == pytest.approx(
        weight @ (40.0 * (1.0 - up) + followed.probability(fails)), rel=1e-8
    )


@pytest.mark.parametrize("crews", [None, 1])
@pytest.mark.parametrize("effect", ["stops", "fails"])
def test_a_tied_plant_s_sensitivities(effect, crews):
    """The change of the unavailability with the supply's failure rate, by
    its chain at two rates; and what the supply is worth."""
    plant = tied_plant(effect, crews)
    rbd = plant.rbd()

    def unavailability(factor):
        supply = replace(plant.parts["s"], fails=factor / 900.0)
        moved = replace(plant, parts={**plant.parts, "s": supply})
        return moved.chain().long_run()["system down"]

    step = 1e-4
    slope = (unavailability(1 + step) - unavailability(1 - step)) / (2 * step)
    found = rbd.parameter_sensitivity()["s"]["reliability.failure_rate"]
    assert found / 900.0 == pytest.approx(-slope, rel=1e-6)
    moved = rbd.with_levers({("s", "reliability.failure_rate"): 1.5 / 900})
    assert moved.dependencies == rbd.dependencies
    assert moved.mean_unavailability() == pytest.approx(
        unavailability(1.5), rel=1e-10
    )


@pytest.mark.parametrize("crews", [None, 1])
@pytest.mark.parametrize("effect", EFFECTS)
def test_the_first_failure_of_lives_that_wear(effect, crews):
    """a, on its supply, or b, their lives and repairs of two stages: a
    life that stands still stays in the stage it is in."""
    plant = Plant(
        PARALLEL,
        {
            "a": Part(1 / 30, 1 / 5, 2, 2),
            "s": Part(1 / 40, 1 / 60, 2, 2),
            "b": Part(1 / 90, 1 / 10, 2, 2),
        },
        [Need(("s",), ("a",), effect, 1)],
        crews=crews,
    )
    rbd = plant.rbd()
    chain = plant.until_failure()
    ended = chain.follow([50, 500], 1.0).probability(lambda s: s is None)
    failed = 1.0 - rbd.first_failure_sf([50.0, 500.0])
    assert failed == pytest.approx(ended, rel=1e-7)
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        plant.mean_until_failure(), rel=1e-7
    )


@pytest.mark.parametrize("crews", [None, 1])
def test_the_first_failure_on_a_supply_with_a_chain_of_its_own(crews):
    """A Markov component's states are not in the others' chain: the first
    failure of what stops or fails with one is refused, but where the loss
    is the system's first failure."""
    supply = MarkovComponent(
        ["on", "off"],
        {("on", "off"): 1 / 900, ("off", "on"): 1 / 50},
        up=["on"],
    )
    for effect in EFFECTS:
        plant = tied_plant(effect, crews)
        parts = {name: part.spec() for name, part in plant.parts.items()}
        plain = plant.rbd()
        rbd = RepairableRBD(
            plant.edges,
            {**parts, "s": supply},
            repair_crews=crews,
            dependencies=plant.rbd().dependencies,
        )
        # a and b on it are each other's spares, and out together: s is in
        # series with the rest.
        assert rbd.mean_time_to_first_failure() == pytest.approx(
            plain.mean_time_to_first_failure(), rel=1e-9
        )
        alone = RepairableRBD(
            plant.edges,
            {**parts, "s": supply},
            repair_crews=crews,
            dependencies=[needs("s", ["a"], effect)],
        )
        if effect == "runs":
            alone.mean_time_to_first_failure()
            continue
        match = r"\(component 's'\), as that of component 'a'"
        for ask in (
            alone.mean_time_to_first_failure,
            lambda: alone.first_failure_sf(100.0),
        ):
            with pytest.raises(NotImplementedError, match=match):
                ask()
        for name in ("mean_time_to_first_failure", "first_failure_sf"):
            assert alone.analysis_routes()[name].route == "refused"


def test_the_supply_held_with_limited_crews():
    plant = tied_plant("fails", 1)
    rbd = plant.rbd()
    for up in (True, False):
        held = {"working_nodes" if up else "broken_nodes": ["s"]}
        found = rbd.mean_unavailability(**held)
        right = plant.holding("s", up).chain().long_run()["system down"]
        assert found == pytest.approx(right, rel=1e-10)
    # With a crew each the set is taken jointly, and none of it is held.
    with pytest.raises(NotImplementedError, match="tied"):
        tied_plant("fails").rbd().mean_unavailability(working_nodes=["s"])


def test_a_start_that_is_never_come_to():
    """Two that stop for each other are never down together, but for a
    start with both down, which the simulation takes."""
    down = {n: NodeState(alive=False) for n in "ab"}
    both = [needs("a", ["b"]), needs("b", ["a"])]
    for crews in (None, 2):
        rbd = RepairableRBD(
            [("in", "a"), ("a", "b"), ("b", "c"), ("c", "out")],
            dict.fromkeys("abc", UNIT),
            dependencies=both,
            repair_crews=crews,
        )
        with pytest.raises(NotImplementedError, match="never comes to"):
            rbd.point_availability(5.0, state=down)
        run = rbd.availability(5.0, mc_samples=10, seed=1, state=down)
        assert run.availability[0] == 0.0


@pytest.mark.parametrize("effect", ["stops", "fails"])
def test_a_start_in_the_long_run_is_the_whole_set_s(effect):
    """Which is a joint one, so that some of the set alone have none."""
    plant = tied_plant(effect)
    rbd = plant.rbd()
    settled = NodeState(stationary=True)
    tied = {node: settled for node in rbd._tied_groups[0].members}
    right = plant.chain().long_run()["system down"]
    for state in ("stationary", dict.fromkeys(plant.names, settled)):
        found = rbd.point_unavailability([0.0, 20.0], state=state)
        assert found == pytest.approx(right, rel=1e-9)
    assert len(tied) < len(plant.names)
    rbd.point_unavailability(20.0, state=tied)
    first = next(iter(tied))
    with pytest.raises(NotImplementedError, match="the long run is a joint"):
        rbd.point_unavailability(20.0, state={first: settled})


@pytest.mark.parametrize("effect", EFFECTS)
def test_copies_of_a_component_beside_a_tied_set(effect):
    plant = tied_plant(effect)
    prices = {
        n: {"repair_cost": 10.0, "acquisition_cost": 1000.0}
        for n in plant.names
    }
    rbd = plant.rbd(prices, downtime_cost_rate=5.0)
    found = rbd.allocate_redundancy(1e5, nodes=["c"], max_units=3)
    assert found.units == {"c": 2}
    drawn = Plant(
        [("in", "a"), ("in", "b")]
        + [(x, y) for x in "ab" for y in ("c", "d")]
        + [("c", "out"), ("d", "out")],
        {**plant.parts, "d": plant.parts["c"]},
        plant.needs,
    )
    run = drawn.chain().long_run()
    assert 1.0 - found.availability == pytest.approx(
        run["system down"], rel=1e-10
    )
    repairs = sum(run[("failures", n)] for n in drawn.names)
    assert found.cost_rate == pytest.approx(
        5.0 * run["system down"] + 10.0 * repairs, rel=1e-10
    )
    if effect == "runs":
        rbd.allocate_redundancy(1e5, nodes=["a"], max_units=2)
        return
    with pytest.raises(NotImplementedError, match="'a' is tied to others"):
        rbd.allocate_redundancy(1e5, nodes=["a"], max_units=2)
    # The rest is allocated availability around the set, which keeps its
    # own.
    given = rbd.availability_allocation(0.935)
    assert set(given.mttf) == {"c"}
    assert given.system_availability == pytest.approx(0.935)
    assert given.availability["a"] == rbd.node_availability()["a"]


@pytest.mark.parametrize(
    "more, message",
    [
        (
            {"a": {**UNIT, "reliability": W([100.0, 2.0], f0=0.1)}},
            "no place for a life with a share of units dead on arrival, as "
            "component 'a' has",
        ),
        (
            {"s": {**UNIT, "repairability": W([10.0, 2.0], lfp_p=0.9)}},
            "no place for repairs that may never end, as those of component "
            "'s' may not",
        ),
        (
            {"s": {**UNIT, "preventive": {"interval": 50.0}}},
            "component 's' has scheduled maintenance",
        ),
    ],
)
def test_what_the_chain_does_not_take_is_simulated(more, message):
    rbd = pair([needs("s", ["a", "b"])], **more)
    routes = rbd.analysis_routes()
    for name in ("mean_availability", "point_availability"):
        with pytest.raises(NotImplementedError, match=message) as refusal:
            getattr(rbd, name)(*([5.0] if name[0] == "p" else []))
        assert "availability()" in str(refusal.value)
        assert routes[name].route == "refused"
        assert routes[name].reason == str(refusal.value)
    assert routes["availability"].route == "simulated"


# -- simulated --------------------------------------------------------------


@pytest.mark.parametrize("seed", [2, 3, 5, 6, 7, 9])
def test_random_plants_of_general_lives_by_simulation(seed):
    """Lives and repairs of up to three stages, dead on arrival or never
    failing by chance, from starts with some down, with and without
    limited crews: each count within five of its standard errors."""
    rng = np.random.default_rng(20_000 + seed)
    plant = generalised(draw(rng), rng)
    end = float(rng.uniform(0.5, 3.0))
    end /= max(part.fails for part in plant.parts.values())
    slow = [n for n in plant.names if plant.parts[n].mends < math.inf]
    most = min(2, plant.crews or 2, len(slow))
    down = tuple(slow[: rng.integers(0, most + 1)])
    followed = plant.chain(down).follow([1000], end / 1000.0)
    n = 1500
    run = plant.rbd().simulate_timelines(
        end,
        mc_samples=n,
        seed=seed,
        state={name: NodeState(alive=False) for name in down} or None,
    )
    pairs = [
        (run.system.downtime, "system down"),
        (run.system.failures, "system failures"),
    ]
    for name in plant.names:
        part = run.components[name]
        pairs.append((part.downtime, ("down", name)))
        pairs.append((part.failures, ("failures", name)))
    checked = 0
    for sample, count in pairs:
        right = float(followed.count(count)[-1])
        if np.count_nonzero(sample) < 30:
            continue
        error = np.std(sample, ddof=1) / math.sqrt(n)
        assert abs(np.mean(sample) - right) < 5.0 * error + 1e-9 * right
        checked += 1
    assert checked >= 4


def test_a_pump_that_cannot_fail_before_an_age():
    """It is safe for the first 100 h that it runs, not by the clock: its
    board is off for 10 h after each 60."""
    pump = {"reliability": E([1 / 20.0], gamma=100.0), "repairability": E([1])}
    run = on_board("stops", pump).simulate_timelines(
        1000.0, mc_samples=500, seed=1
    )
    first = np.array([one.changes[0] for one in run.components["pump"]])
    ran = first - 10.0 * np.floor(first / 70.0)
    assert first.min() > 110.0 and ran.min() > 100.0
    error = ran.std(ddof=1) / math.sqrt(500)
    assert abs(ran.mean() - 120.0) < 4.0 * error


def test_a_run_beside_a_tied_set_conditional_on_what_it_simulates():
    """The tied set is taken exactly, given the history of a component
    that needs simulating; one in the set cannot be simulated apart."""
    plant = tied_plant("fails")
    worn = {
        "reliability": W([800.0, 2.0]),
        "repairability": E([1 / 15]),
        "repair": {"model": "kijima2", "q": 0.5},
    }
    rbd = RepairableRBD(
        [("in", "a"), ("in", "b"), ("a", "c"), ("b", "c")]
        + [("c", "worn"), ("worn", "out")],
        {**{n: part.spec() for n, part in plant.parts.items()}, "worn": worn},
        dependencies=[needs("s", ["a", "b"], "fails")],
    )
    run = rbd.availability(2000.0, mc_samples=200, seed=5, conditional=True)
    assert run.conditional.modules == ("worn",)
    plain = rbd.availability(
        2000.0, mc_samples=1500, seed=6, conditional=False
    )
    one = run.mean_availability_interval()
    other = plain.mean_availability_interval()
    assert one.standard_error < other.standard_error
    error = math.hypot(one.standard_error, other.standard_error)
    assert abs(one.estimate - other.estimate) < 4.0 * error
    imperfect = {
        **plant.parts["s"].spec(),
        "reliability": W([300.0, 2.0]),
        "repair": {"model": "kijima2", "q": 0.5},
    }
    tied = plant.rbd({"s": imperfect})
    with pytest.raises(NotImplementedError, match="tied together"):
        tied.availability(100.0, mc_samples=5, conditional=True)


def test_a_run_s_means_are_the_chain_s():
    """cost() takes the exact expected value where there is one."""
    plant = tied_plant("fails", 1)
    rbd = plant.rbd({"a": {"repair_cost": 10.0}}, downtime_cost_rate=5.0)
    followed = plant.chain().follow([1000], 0.7)
    right = 5.0 * followed.count("system down")[-1]
    right += 10.0 * followed.count(("failures", "a"))[-1]
    found = rbd.cost(700.0, mc_samples=20, seed=1).mean
    assert found == pytest.approx(right, rel=1e-8)


def test_numba_s_loop_leaves_them_to_python():
    rbd = on_board("stops")
    with pytest.raises(NotImplementedError, match="lives depend on others"):
        rbd.availability(100.0, mc_samples=5, seed=1, engine="numba")
    pytest.importorskip("numba")
    running = on_board("runs").simulate_timelines(
        300.0, mc_samples=1, seed=1, engine="numba"
    )
    found = running.system[0].changes.tolist()
    assert found == changes(on_board("runs"))[2]


# -- missions, and what is saved --------------------------------------------


def two_pumps(effect="stops"):
    models = {"a": E([1e-3]), "b": E([2e-3]), "s": E([1e-4]), "u": E([5e-5])}
    return NonRepairableRBD(
        PARALLEL,
        models,
        dependencies=[needs("s", ["a", "b"], effect), needs("u", ["s"])],
    )


def test_a_mission_on_components_that_need_others():
    """Both supplies are needed wherever a pump is; what a pump not needed
    needs is not."""
    rbd = two_pumps()
    phases = [MissionPhase("one", 100.0), MissionPhase("other", 50.0)]
    mission = PhasedMission.from_diagram(rbd, phases)
    assert mission.reliability() == pytest.approx(rbd.sf(150.0), rel=1e-13)
    single = NonRepairableRBD(
        PARALLEL,
        {"a": E([1e-3]), "b": E([2e-3]), "s": E([1e-4])},
        dependencies=[needs("s", ["b"])],
    )
    idle = MissionPhase("one", 100.0, blocks={"b": "not_needed"})
    alone = PhasedMission.from_diagram(single, [idle])
    # b is taken as working, and s with it: nothing can fail.
    assert alone.reliability() == 1.0


@pytest.mark.parametrize("repaired", ["s", "u"])
def test_a_mission_that_repairs_a_supply(repaired):
    """Its blocks age on whatever they have lost: as they do where the
    dependents run on."""
    phases = [MissionPhase("one", 100.0)]
    repairs = {repaired: E([0.1])}
    with pytest.raises(ValueError, match="effect='runs'"):
        PhasedMission.from_diagram(two_pumps(), phases, repairability=repairs)
    # One not needed by any that stops is repaired as it is.
    pumps = PhasedMission.from_diagram(
        two_pumps(), phases, repairability={"a": E([0.1])}
    )
    assert pumps.reliability() > two_pumps().sf(100.0)


def test_a_diagram_with_dependencies_is_saved_and_read_back():
    """As a type of its own, which an older release refuses to read."""
    rbd = two_pumps("fails")
    saved = json.loads(rbd.to_json())
    assert saved["type"] == "NonRepairableRBD with dependencies"
    for read in (NonRepairableRBD, RBD):
        again = read.from_dict(saved)
        assert repr(again.dependencies) == repr(rbd.dependencies)
        assert again.sf(500.0) == rbd.sf(500.0)
        assert again.to_dict() == rbd.to_dict()
    plain = NonRepairableRBD(PARALLEL, {"a": E([1.0]), "b": E([1.0])})
    assert plain.to_dict()["type"] == "NonRepairableRBD"
    plant = replace(
        tied_plant("fails", 1),
        needs=[Need(("s", "c"), ("a",), "fails", 1)],
        edges=PARALLEL
        + [("in", "c"), ("c", "out"), ("in", "s"), ("s", "out")],
    )
    repairable = plant.rbd()
    saved = json.loads(repairable.to_json())
    assert saved["type"] == "RepairableRBD with dependencies"
    again = RepairableRBD.from_dict(saved)
    assert repr(again.dependencies) == repr(repairable.dependencies)
    assert again.mean_availability() == repairable.mean_availability()
    run = again.simulate_timelines(5e3, mc_samples=20, seed=4)
    same = repairable.simulate_timelines(5e3, mc_samples=20, seed=4)
    assert run.system.downtime.tolist() == same.system.downtime.tolist()


def test_a_repaired_fault_tree_s_dependents_run_on():
    """What a dependent does while its trigger is down is stated once for
    diagrams, and a fault tree's FDEP gate says the same of one that runs
    on: a repaired tree of them is the diagram with ``effect="runs"``."""
    rates = {"a": (1 / 300, 1 / 30), "b": (1 / 500, 1 / 20)}
    rates["s"] = (1 / 900, 1 / 50)
    events = {
        n: {"reliability": E([fails]), "repairability": E([mends])}
        for n, (fails, mends) in rates.items()
    }
    tree = FaultTree(
        {"top": ("and", ["a", "b"]), "f": ("fdep", "s", ["a", "b"])},
        events,
        top="top",
    )
    diagram = RepairableRBD(
        PARALLEL, events, dependencies=[needs("s", ["a", "b"], "runs")]
    )
    assert tree.mean_unavailability() == pytest.approx(
        diagram.mean_unavailability(), rel=1e-13
    )
