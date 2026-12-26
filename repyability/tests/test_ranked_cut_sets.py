"""The cut sets a report asks for: the most likely first, each with its
share of the top event's probability, and those up to an order
(``FaultTree.ranked_cut_sets`` and ``minimal_cut_sets``)."""

import copy
import itertools
import json
import math
import pickle
import random

import numpy as np
import pytest
import surpyval as surv

from repyability import BetaFactor, CCFGroup, FaultTree, RankedCutSet
from repyability.rbd.shannon import _minimal_cut_sets, _shannon_plan

#: The pressure tank of NASA's Fault Tree Handbook with Aerospace
#: Applications (version 1.1, August 2002), Figure 10-14 and Table 10-1
#: (p. 124 and 125).
PRESSURE_TANK = (
    {
        "E1": ("or", ["T", "E2"]),
        "E2": ("or", ["K2", "E3"]),
        "E3": ("and", ["S", "E4"]),
        "E4": ("or", ["S1", "E5"]),
        "E5": ("or", ["K1", "R"]),
    },
    {"T": 5e-6, "K2": 3e-5, "S": 1e-4, "K1": 3e-5, "R": 1e-4, "S1": 3e-5},
)


def test_the_pressure_tank_s_published_cut_sets_and_importances():
    # P. 125 and 126: the cut sets, their probabilities, and "the ratio of
    # the minimal cut set probability to the total system probability".
    tree = FaultTree(*PRESSURE_TANK)
    ranked = tree.ranked_cut_sets()
    assert [sorted(c.events) for c in ranked[:3]] == [
        ["K2"],
        ["T"],
        ["R", "S"],
    ]
    published = {
        ("T",): 5e-6,
        ("K2",): 3e-5,
        ("K1", "S"): 3e-9,
        ("R", "S"): 1e-8,
        ("S", "S1"): 3e-9,
    }
    assert {
        tuple(sorted(c.events)): pytest.approx(c.probability, rel=1e-13)
        for c in ranked
    } == published
    shares = {tuple(sorted(c.events)): c.share for c in ranked}
    assert round(100 * shares[("T",)]) == 14
    assert round(100 * shares[("K2",)]) == 86
    assert all(
        share < 0.001 for events, share in shares.items() if len(events) == 2
    )
    assert [c.order for c in ranked] == [1, 1, 2, 2, 2]


def random_tree(rng, n=9):
    """A tree of ``n`` events whose gates share some of them."""
    events = [f"e{i}" for i in range(n)]
    gates = {}
    for i in range(5):
        inputs = rng.sample(events, rng.randint(2, 4))
        gates[f"g{i}"] = rng.choice(
            [("or", inputs), ("and", inputs), ("vote", 2, inputs)]
        )
    for name, below in (("l", ["g0", "g1", "g2"]), ("r", ["g3", "g4"])):
        gates[name] = rng.choice(
            [("or", below), ("and", below), ("vote", 2, below)]
        )
    used = {x for gate in gates.values() for x in gate[-1]}
    gates["top"] = (
        rng.choice(["or", "and"]),
        ["l", "r"] + [e for e in events if e not in used],
    )
    return FaultTree(gates, {e: rng.uniform(0.001, 0.5) for e in events})


@pytest.mark.parametrize("seed", range(30))
def test_those_up_to_an_order_are_the_small_ones_of_all(seed):
    tree = random_tree(random.Random(seed))
    every = tree.minimal_cut_sets()
    for order in range(1, 10):
        # Listed before the whole list is, and after.
        fresh = FaultTree(tree.gates, tree.events)
        small = [c for c in every if len(c) <= order]
        assert fresh.minimal_cut_sets(max_order=order) == small
        assert tree.minimal_cut_sets(order) == small
        ranked = tree.ranked_cut_sets(max_order=order)
        assert ranked == [c for c in tree.ranked_cut_sets() if c[0] in small]


def test_a_vote_s_cut_sets_up_to_an_order():
    # Two of three trains, each failed by a part of its own or by a pair,
    # with nothing shared: three pairs, six threes and three fours.
    gates = {"top": ("vote", 2, ["t1", "t2", "t3"])}
    for i in "123":
        gates[f"t{i}"] = ("or", [f"a{i}", f"p{i}"])
        gates[f"p{i}"] = ("and", [f"b{i}", f"c{i}"])
    events = {f"{x}{i}": 0.1 for x in "abc" for i in "123"}
    tree = FaultTree(gates, events)
    every = tree.minimal_cut_sets()
    assert [len(c) for c in every] == [2] * 3 + [3] * 6 + [4] * 3
    for order in range(1, 6):
        assert tree.minimal_cut_sets(order) == [
            c for c in every if len(c) <= order
        ]


@pytest.mark.parametrize("seed", range(20))
def test_the_ranking_against_every_state_counted(seed):
    tree = random_tree(random.Random(200 + seed), n=8)
    q = tree.events
    # The states the top event occurs in, and each cut set's chance of
    # having occurred in one of them.
    top, together = [], {c: [] for c in tree.minimal_cut_sets()}
    for state in itertools.product((False, True), repeat=len(q)):
        happened = {e for e, s in zip(q, state) if s}
        if not tree.occurs(happened):
            assert not any(c <= happened for c in together)
            continue
        chance = math.prod(q[e] if s else 1.0 - q[e] for e, s in zip(q, state))
        top.append(chance)
        for c in together:
            if c <= happened:
                together[c].append(chance)
    ranked = tree.ranked_cut_sets()
    assert {c.events for c in ranked} == set(together)
    chances = [c.probability for c in ranked]
    assert chances == sorted(chances, reverse=True)
    for c in ranked:
        want = math.fsum(together[c.events])
        assert c.probability == pytest.approx(want, rel=1e-12)
        assert c.share == pytest.approx(want / math.fsum(top), rel=1e-12)
        assert c.order == len(c.events)
    # Together they are the top event, which has one of them at least.
    assert math.fsum(c.share for c in ranked) >= 1.0 - 1e-12


def test_the_first_so_many():
    tree = FaultTree(*PRESSURE_TANK)
    every = tree.ranked_cut_sets()
    for count in range(1, 8):
        first = tree.ranked_cut_sets(count=count)
        assert first == every[:count]
        assert [c.share for c in first] == [c.share for c in every[:count]]
    assert tree.ranked_cut_sets(None, 1) == every[:1]
    # The largest of the pairs, though not of all: the order comes first.
    assert tree.ranked_cut_sets(count=3, max_order=1) == every[:2]


def test_a_tree_of_more_cut_sets_than_can_be_listed_gives_its_small_ones():
    # A million million million million of order 24, and three small ones,
    # one through the core that a shared part makes.
    trains = [f"train {i}" for i in range(24)]
    parts = {x: [f"{x}, part {j}" for j in range(10)] for x in trains}
    gates = {
        "top": ("or", ["no train", "valve", "pair"]),
        "pair": ("and", ["a", "either"]),
        "either": ("or", ["b", "train 0, part 0"]),
        "no train": ("and", trains),
        **{x: ("or", inputs) for x, inputs in parts.items()},
    }
    events = {"valve": 1e-6, "a": 1e-3, "b": 1e-3}
    events |= {p: 0.01 for inputs in parts.values() for p in inputs}
    tree = FaultTree(gates, events)
    assert tree.minimal_cut_sets(max_order=3) == [
        frozenset({"valve"}),
        frozenset({"a", "b"}),
        frozenset({"a", "train 0, part 0"}),
    ]
    first = tree.ranked_cut_sets(count=1, max_order=2)[0]
    assert first.events == {"a", "train 0, part 0"}
    assert first.probability == pytest.approx(1e-5, rel=1e-13)
    pair = 1e-3 * (1 - (1 - 1e-3) * (1 - 0.01))
    # The trains add some 1e-24.
    top = 1 - (1 - pair) * (1 - 1e-6)
    assert first.share == pytest.approx(1e-5 / top, rel=1e-9)


def test_the_core_s_cut_sets_up_to_an_order():
    # A bridge's plan, read for its cut sets of up to so many parts.
    paths = [frozenset(s) for s in ("ad", "be", "ace", "bcd")]
    plan = _shannon_plan(paths)
    every = _minimal_cut_sets(plan)
    assert every == {frozenset(s) for s in ("ab", "de", "ace", "bcd")}
    for order in range(5):
        assert _minimal_cut_sets(plan, max_order=order) == {
            c for c in every if len(c) <= order
        }


def test_over_time_and_with_a_common_cause():
    pump = surv.Weibull.from_params([8000.0, 1.8])
    valve = surv.Weibull.from_params([20000.0, 1.5])
    gates = {
        "no cooling": ("or", ["no flow", "valve"]),
        "no flow": ("and", ["pump 1", "pump 2"]),
    }
    events = {"pump 1": pump, "pump 2": pump, "valve": valve}
    t, beta = 5000.0, 0.2
    alone = FaultTree(gates, events).ranked_cut_sets(t)
    group = CCFGroup(["pump 1", "pump 2"], BetaFactor(beta, basis="rate"))
    grouped = FaultTree(gates, events, ccf_groups=[group]).ranked_cut_sets(t)
    p, v = pump.ff(t), valve.ff(t)
    hazard = -math.log1p(-p)
    shared, own = (-math.expm1(-s * hazard) for s in (beta, 1 - beta))
    for ranked, both in (
        (alone, p**2),
        (grouped, shared + (1 - shared) * own**2),
    ):
        top = v + (1 - v) * both
        assert [sorted(c.events) for c in ranked] == [
            ["pump 1", "pump 2"],
            ["valve"],
        ]
        assert ranked[0].probability == pytest.approx(both, rel=1e-12)
        assert ranked[0].share == pytest.approx(both / top, rel=1e-12)
        assert ranked[1].share == pytest.approx(v / top, rel=1e-12)


def test_a_top_event_that_cannot_occur_has_no_shares():
    tree = FaultTree({"top": ("and", ["a", "b"])}, {"a": 0.0, "b": 0.5})
    (only,) = tree.ranked_cut_sets()
    assert only == (frozenset({"a", "b"}), 0.0)
    assert math.isnan(only.share)


def test_an_entry_is_the_pair_it_always_was():
    tree = FaultTree(
        {"top": ("or", ["a", "both"]), "both": ("and", ["b", "c"])},
        {"a": 0.05, "b": 0.1, "c": 0.1},
    )
    first, second = tree.ranked_cut_sets()
    assert isinstance(first, RankedCutSet) and isinstance(first, tuple)
    assert first == (frozenset({"a"}), 0.05)
    events, probability = first
    assert (events, probability) == (first.events, first.probability)
    assert dict(tree.ranked_cut_sets()) == {
        frozenset({"a"}): 0.05,
        frozenset({"b", "c"}): 0.1 * 0.1,
    }
    top = 0.05 + 0.95 * 0.01
    assert first.share == pytest.approx(0.05 / top, rel=1e-14)
    assert repr(second) == (
        "RankedCutSet({'b', 'c'}, probability=0.01, share=0.168067)"
    )
    # Copied, sent to another process and saved whole.
    for again in (
        copy.copy(second),
        copy.deepcopy(second),
        pickle.loads(pickle.dumps(second)),
    ):
        assert again == second and again.share == second.share
        assert isinstance(again, RankedCutSet)
    assert json.loads(json.dumps(second.to_dict())) == {
        "events": ["b", "c"],
        "probability": second.probability,
        "share": second.share,
        "order": 2,
    }
    with pytest.raises(AttributeError):
        first.share = 1.0


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2", np.nan])
def test_a_count_and_an_order_are_whole_numbers(bad):
    tree = FaultTree(*PRESSURE_TANK)
    with pytest.raises(ValueError, match="count must be a whole number"):
        tree.ranked_cut_sets(count=bad)
    with pytest.raises(ValueError, match="max_order must be a whole number"):
        tree.ranked_cut_sets(max_order=bad)
    with pytest.raises(ValueError, match="max_order must be a whole number"):
        tree.minimal_cut_sets(max_order=bad)
