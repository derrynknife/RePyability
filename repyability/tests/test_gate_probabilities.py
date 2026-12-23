"""Every gate's own probability (``FaultTree.gate_probabilities``), against
every state of the events counted, closed forms and the top event's."""

import itertools
import math
import random

import numpy as np
import pytest
import surpyval as surv

from repyability import MGL, BetaFactor, CCFGroup, FaultTree
from repyability.rbd import _ccf_modules
from repyability.tests.catalogue import fault_tree_kinds

E = surv.Exponential.from_params


def occurs(gates, x, happened):
    """Whether the gate (or event) ``x`` has occurred, by the gates' own
    definitions, when the events ``happened`` have."""
    if x not in gates:
        return x in happened
    kind, *rest = gates[x]
    inputs = [occurs(gates, c, happened) for c in rest[-1]]
    if kind == "not":
        return not inputs[0]
    needed = {"or": 1, "and": len(inputs)}.get(kind) or rest[0]
    return sum(inputs) >= needed


def counted(gates, q):
    """Each gate's probability: that of every state of the events in which
    it has occurred, added up."""
    out = {g: 0.0 for g in gates}
    for state in itertools.product((False, True), repeat=len(q)):
        happened = {e for e, s in zip(q, state) if s}
        chance = math.prod(q[e] if s else 1.0 - q[e] for e, s in zip(q, state))
        for g in gates:
            if occurs(gates, g, happened):
                out[g] += chance
    return out


def random_gates(rng, events, inverted=False):
    """A tree whose gates share events and gates, ``inverted`` with a NOT
    gate among them."""
    gates = {}
    for i in range(4):
        inputs = rng.sample(events, rng.randint(2, 4))
        gates[f"g{i}"] = rng.choice(
            [("or", inputs), ("and", inputs), ("vote", 2, inputs)]
        )
    middle = ["g0", "g1", "g2"]
    if inverted:
        gates["not g1"] = ("not", ["g1"])
        middle[1] = "not g1"
    gates["left"] = rng.choice(
        [("or", middle), ("and", middle), ("vote", 2, middle)]
    )
    gates["right"] = rng.choice([("or", ["g3", "g0"]), ("and", ["g3", "g1"])])
    used = {x for gate in gates.values() for x in gate[-1]}
    gates["top"] = (
        rng.choice(["or", "and"]),
        ["left", "right"] + [e for e in events if e not in used],
    )
    return gates


def assert_each(got, want, rel=1e-12):
    assert list(got) == list(want)
    for g in want:
        assert got[g] == pytest.approx(want[g], rel=rel, abs=0.0), g


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_every_gate_against_every_state_counted(seed, inverted):
    rng = random.Random(seed)
    q = {f"e{i}": rng.uniform(0.001, 0.6) for i in range(7)}
    gates = random_gates(rng, list(q), inverted)
    tree = FaultTree(gates, q)
    got = tree.gate_probabilities()
    assert_each(got, counted(gates, q))
    assert got["top"] == tree.top_event_probability()


def test_a_repeated_event_is_repeated_only_where_it_is():
    # The supply is repeated below the top and not below either channel.
    tree = FaultTree(
        {
            "no output": ("and", ["channel A", "channel B"]),
            "channel A": ("or", ["supply", "pump A"]),
            "channel B": ("or", ["supply", "pump B"]),
        },
        {"supply": 0.01, "pump A": 0.1, "pump B": 0.2},
    )
    assert_each(
        tree.gate_probabilities(),
        {
            "no output": 0.01 + 0.99 * 0.1 * 0.2,
            "channel A": 1 - 0.99 * 0.9,
            "channel B": 1 - 0.99 * 0.8,
        },
        rel=1e-14,
    )


def test_lives_over_time():
    pump = surv.Weibull.from_params([8000.0, 1.8])
    valve = surv.LogNormal.from_params([9.0, 0.8])
    tree = FaultTree(
        {
            "no cooling": ("or", ["no flow", "valve"]),
            "no flow": ("and", ["pump 1", "pump 2"]),
        },
        {"pump 1": pump, "pump 2": pump, "valve": valve},
    )
    t = np.array([[1.0, 500.0], [5000.0, 20000.0]])
    got = tree.gate_probabilities(t)
    both = pump.ff(t) ** 2
    np.testing.assert_allclose(got["no flow"], both, rtol=1e-13)
    np.testing.assert_allclose(
        got["no cooling"], both + (1 - both) * valve.ff(t), rtol=1e-13
    )
    assert got["no flow"].shape == t.shape
    # A number for a number.
    one = tree.gate_probabilities(500.0)
    assert {type(p) for p in one.values()} == {float}
    assert one["no flow"] == got["no flow"][0, 1]
    with pytest.raises(ValueError, match="t is required"):
        tree.gate_probabilities()


# -- common causes ------------------------------------------------------------


def written_out(gates, groups):
    """The gates with each group's causes drawn as events: a member any of
    its own failure and the causes that strike it."""
    struck = {m: causes for causes in groups for m in causes["members"]}
    out = {
        g: (*head, [f"any {x}" if x in struck else x for x in inputs])
        for g, (*head, inputs) in gates.items()
    }
    for member, causes in struck.items():
        out[f"any {member}"] = (
            "or",
            [member]
            + [
                name for name, hit in causes["causes"].items() if member in hit
            ],
        )
    return out


def split(members, q, beta, gamma=None):
    """A group splitting its members' cumulative hazard: each cause's name
    and members, the group, and each cause's chance of having struck."""
    hazard = -math.log1p(-q)
    if gamma is None:
        shares = {"own": 1 - beta, "all": beta}
        causes = {f"all {members}": members}
    else:
        shares = {"own": 1 - beta, 2: beta * (1 - gamma) / 2, 3: beta * gamma}
        causes = {
            f"cause {pair}": pair
            for pair in itertools.combinations(members, 2)
        } | {f"all {members}": members}
    chances = {
        name: -math.expm1(
            -hazard * shares.get(len(hit) if gamma is not None else "all")
        )
        for name, hit in causes.items()
    } | {m: -math.expm1(-hazard * shares["own"]) for m in members}
    model = (
        BetaFactor(beta, basis="rate")
        if gamma is None
        else MGL(beta, gamma, basis="rate")
    )
    return (
        {"members": members, "causes": causes},
        CCFGroup(list(members), model),
        chances,
    )


@pytest.mark.parametrize("seed", range(10))
def test_common_causes_strike_where_a_gate_has_their_members(seed):
    # Two groups, wherever their members fall: all, some or none of them
    # below a gate.
    rng = random.Random(100 + seed)
    events = [f"e{i}" for i in range(7)]
    trio = rng.sample(events, 3)
    pair = [e for e in events if e not in trio][:2]
    q = {e: rng.uniform(0.01, 0.6) for e in events}
    q |= {e: q[trio[0]] for e in trio} | {e: q[pair[0]] for e in pair}
    three = split(
        tuple(trio), q[trio[0]], rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
    )
    two = split(tuple(pair), q[pair[0]], rng.uniform(0.1, 0.9))
    gates = random_gates(rng, events)
    tree = FaultTree(
        gates,
        {e: E([-math.log1p(-p)]) for e, p in q.items()},
        ccf_groups=[three[1], two[1]],
    )
    got = tree.gate_probabilities(1.0)
    want = counted(
        written_out(gates, [three[0], two[0]]),
        {e: p for e, p in q.items() if e not in trio + pair}
        | three[2]
        | two[2],
    )
    assert_each(got, {g: want[g] for g in gates}, rel=1e-11)
    assert got["top"] == tree.top_event_probability(1.0)


def test_many_groups_across_the_trains(monkeypatch):
    # Eight parts of each of three trains, a group of each kind of part
    # across the three: past the combinations worked out one by one, their
    # causes are written out, for the top event and for a gate that holds
    # two of a group's three, or seven of the groups.
    gates = {
        "no flow": ("or", ["all trains", "all halves"]),
        "all trains": ("and", ["two trains", "train c"]),
        "two trains": ("and", ["train a", "train b"]),
        "all halves": ("and", ["two halves", "half c"]),
        "two halves": ("and", ["half a", "half b"]),
    }
    for x in "abc":
        gates[f"train {x}"] = ("or", [f"{i}{x}" for i in range(8)])
        gates[f"half {x}"] = ("or", [f"{i}{x}" for i in range(7)])
    q, beta = 0.05, 0.2
    groups = [
        CCFGroup([f"{i}{x}" for x in "abc"], BetaFactor(beta))
        for i in range(8)
    ]
    written = set()
    expanded = FaultTree._ccf_expanded

    def recorded(self, chosen, gate, groups):
        written.add(gate)
        return expanded(self, chosen, gate, groups)

    monkeypatch.setattr(FaultTree, "_ccf_expanded", recorded)
    assert 2**7 > _ccf_modules.COMBINATIONS
    events = {f"{i}{x}": q for i in range(8) for x in "abc"}
    got = FaultTree(gates, events, ccf_groups=groups).gate_probabilities()
    assert written == {
        name for name in gates if name[:4] not in ("trai", "half")
    }

    def failed(trains, parts):
        """So many trains of so many parts all failed: one of the shared
        causes has struck, or each has a part failed on its own."""
        no_cause = (1 - beta * q) ** parts
        alone = 1 - (1 - (1 - beta) * q) ** parts
        return 1 - no_cause * (1 - alone**trains)

    want = {
        # Every half failed is every train failed.
        "no flow": failed(3, 8),
        "all trains": failed(3, 8),
        "two trains": failed(2, 8),
        "all halves": failed(3, 7),
        "two halves": failed(2, 7),
    }
    for x in "abc":
        want |= {f"train {x}": failed(1, 8), f"half {x}": failed(1, 7)}
    assert_each(got, want, rel=1e-11)


# -- repaired and tested events -----------------------------------------------


def test_repaired_and_tested_events():
    fail, repair = 1e-3, 0.05
    hidden, interval = 2e-4, 500.0
    pump = {"reliability": E([fail]), "repairability": E([repair])}
    valve = {
        "reliability": E([hidden]),
        "repairability": "instant",
        "inspection": {"interval": interval},
    }
    tree = FaultTree(
        {
            "loss": ("or", ["no flow", "valves", "operator"]),
            "no flow": ("and", ["pump 1", "pump 2"]),
            "valves": ("vote", 2, ["valve 1", "valve 2", "pump 1"]),
        },
        {
            "pump 1": pump,
            "pump 2": pump,
            "valve 1": valve,
            "valve 2": valve,
            "operator": 0.002,
        },
    )
    for t in (40.0, 499.0, 501.0, 1730.0):
        down = fail / (fail + repair) * -math.expm1(-(fail + repair) * t)
        unseen = -math.expm1(-hidden * (t % interval))
        q = {
            "pump 1": down,
            "pump 2": down,
            "valve 1": unseen,
            "valve 2": unseen,
            "operator": 0.002,
        }
        got = tree.gate_probabilities(t)
        assert_each(got, counted(tree.gates, q), rel=1e-7)
        assert got["loss"] == tree.point_unavailability(t)


def test_repaired_events_with_a_common_cause():
    # The two pumps and the cause that fails both, each repaired by a crew
    # of its own, as a Markov chain on which pumps are down.
    fail, repair, beta, t = 1e-3, 0.02, 0.3, 60.0
    pump = {"reliability": E([fail]), "repairability": E([repair])}
    seal = {"reliability": E([5e-4]), "repairability": E([repair])}
    tree = FaultTree(
        {
            "loss": ("or", ["no flow", "one side"]),
            "no flow": ("and", ["pump 1", "pump 2"]),
            "one side": ("and", ["pump 1", "seal"]),
        },
        {"pump 1": pump, "pump 2": pump, "seal": seal},
        ccf_groups=[
            CCFGroup(["pump 1", "pump 2"], BetaFactor(beta, basis="rate"))
        ],
    )
    own, both = (1 - beta) * fail, beta * fail
    # The states: both up, one down, both down.
    rates = np.array(
        [
            [-(2 * own + both), 2 * own, both],
            [repair, -(repair + own + both), own + both],
            [0.0, 2 * repair, -2 * repair],
        ]
    )
    values, vectors = np.linalg.eig(rates.T)
    start = np.linalg.solve(vectors, np.array([1.0, 0.0, 0.0]))
    state = np.real(vectors @ (np.exp(values * t) * start))
    pump_1 = state[1] / 2 + state[2]
    leak = 5e-4 / (5e-4 + repair) * -math.expm1(-(5e-4 + repair) * t)
    assert_each(
        tree.gate_probabilities(t),
        {
            "loss": state[2] + state[1] / 2 * leak,
            "no flow": state[2],
            "one side": pump_1 * leak,
        },
        rel=1e-9,
    )


# -- dynamic gates ------------------------------------------------------------


def test_gates_above_below_and_beside_a_dynamic_gate():
    # Exponential lives, each dynamic gate a closed form.
    a, b, c, d = 1e-3, 2e-3, 5e-4, 3e-3
    tree = FaultTree(
        {
            "top": ("or", ["order", "standby", "side"]),
            "order": ("pand", ["either", "motor"]),
            "either": ("or", ["guard 1", "guard 2"]),
            "standby": ("spare", ["duty", "spare"]),
            "side": ("and", ["duct", "motor 2"]),
        },
        {
            "guard 1": E([a]),
            "guard 2": E([b]),
            "motor": E([c]),
            "duty": E([d]),
            "spare": E([d]),
            "duct": E([a]),
            "motor 2": E([b]),
        },
    )
    t = np.array([100.0, 700.0, 4000.0])

    def ends(rate):
        return -np.expm1(-rate * t)

    guard = a + b
    # The guards' first failure, then the motor's.
    order = ends(c) - c / (c + guard) * ends(c + guard)
    standby = 1 - np.exp(-d * t) * (1 + d * t)
    side = ends(a) * ends(b)
    want = {
        "top": 1 - (1 - order) * (1 - standby) * (1 - side),
        "order": order,
        "either": ends(guard),
        "standby": standby,
        "side": side,
    }
    got = tree.gate_probabilities(t)
    assert list(got) == list(want)
    for g in want:
        np.testing.assert_allclose(got[g], want[g], rtol=1e-7, err_msg=g)
    np.testing.assert_array_equal(got["top"], tree.top_event_probability(t))

    n = 200_000
    drawn = tree.gate_probabilities(t, method="simulate", mc_samples=n, seed=5)
    np.testing.assert_array_equal(
        drawn["top"],
        tree.top_event_probability(t, method="simulate", mc_samples=n, seed=5),
    )
    for g in want:
        error = np.sqrt(want[g] * (1 - want[g]) / n)
        assert np.all(np.abs(drawn[g] - want[g]) < 4 * error), g
    # What holds no dynamic gate, nor is below one, stays exact.
    np.testing.assert_allclose(drawn["side"], side, rtol=1e-13)


def test_a_part_that_is_simulated_gives_its_gates_too():
    # The duty pump feeds the PAND as well, so the two dynamic gates are no
    # modules: simulated together, one from the other's simulations.
    guard, pump = 5e-5, 2e-4
    tree = FaultTree(
        {
            "loss": ("or", ["hazard", "no flow"]),
            "hazard": ("pand", ["guard", "duty"]),
            "no flow": ("spare", ["duty", "standby"]),
        },
        {"guard": E([guard]), "duty": E([pump]), "standby": E([pump])},
    )
    with pytest.raises(NotImplementedError, match="method='simulate'"):
        tree.gate_probabilities(5000.0)
    n, t = 200_000, 5000.0
    drawn = tree.gate_probabilities(t, method="simulate", mc_samples=n, seed=3)
    both = guard + pump
    hazard = -math.expm1(-pump * t) - pump / both * -math.expm1(-both * t)
    no_flow = 1 - math.exp(-pump * t) * (1 + pump * t)
    for g, p in (("hazard", hazard), ("no flow", no_flow)):
        assert abs(drawn[g] - p) < 4 * math.sqrt(p * (1 - p) / n), g
    assert drawn["loss"] == tree.top_event_probability(
        t, method="simulate", mc_samples=n, seed=3
    )
    # The same simulations: a gate above has occurred in every one in
    # which a gate below it has.
    assert drawn["loss"] >= max(drawn["hazard"], drawn["no flow"])


def test_a_functional_dependency_is_no_gate_with_a_probability():
    tree = FaultTree(
        {
            "no flow": ("and", ["pump 1", "pump 2"]),
            "power": ("fdep", "supply", ["pump 1", "pump 2"]),
            "either": ("or", ["no flow", "one"]),
            "one": ("and", ["pump 1", "valve"]),
        },
        {"pump 1": 0.1, "pump 2": 0.1, "supply": 0.02, "valve": 0.3},
        top="either",
    )
    pump = 1 - 0.98 * 0.9
    assert_each(
        tree.gate_probabilities(),
        {
            "no flow": 0.02 + 0.98 * 0.01,
            "either": 0.02 + 0.98 * (0.01 + 0.09 * 0.3),
            "one": pump * 0.3,
        },
        rel=1e-13,
    )


def test_the_options_are_checked():
    tree = FaultTree({"top": ("or", ["a", "b"])}, {"a": 0.1, "b": 0.2})
    with pytest.raises(ValueError, match="method"):
        tree.gate_probabilities(method="numerical")
    with pytest.raises(ValueError, match="mc_samples"):
        tree.gate_probabilities(mc_samples=100)
    with pytest.raises(ValueError, match="this tree has none"):
        tree.gate_probabilities(method="simulate")


@pytest.mark.parametrize("name", sorted(fault_tree_kinds()))
def test_the_top_gate_s_is_the_top_event_s(name):
    tree = fault_tree_kinds()[name]
    t = 50.0
    options = {}
    if tree.analysis_routes()["gate_probabilities"].route == "refused":
        options = {"method": "simulate", "mc_samples": 500, "seed": 1}
    got = tree.gate_probabilities(t, **options)
    assert got[tree.top] == tree.top_event_probability(t, **options)
    named = [g for g, gate in tree.gates.items() if gate[0] != "fdep"]
    assert list(got) == named
