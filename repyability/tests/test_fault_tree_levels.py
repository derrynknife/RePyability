"""Level gates in a ``FaultTree`` (``_ft_levels``), which ask at what level
a component is: against every state of the components counted, in exact
arithmetic, and against closed forms and small chains written out."""

import itertools
import json
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.integrate
import scipy.linalg
import surpyval as surv

from repyability import (
    BetaFactor,
    CCFGroup,
    DegradingNode,
    EventTree,
    FaultTree,
    MarkovComponent,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params
#: The levels of a component that has two: it works, or has failed.
UP, FAILED = 1.0, 0.0


# -- every state counted ------------------------------------------------------


class Counted:
    """A tree over components each at one of its levels, by every state.

    ``components`` gives each one's levels, the best first, and their
    probabilities, a basic event's as ``{UP: 1 - p, FAILED: p}``, in
    ``Fraction``s."""

    def __init__(self, gates, components, top="top"):
        self.gates, self.components, self.top = gates, components, top
        self.states = [
            dict(zip(components, at))
            for at in itertools.product(*components.values())
        ]
        # The levels that the gates tell apart: those level gates ask about,
        # and 0 for a component that another gate takes itself.
        asked = {name: set() for name in components}
        for kind, *head, inputs in gates.values():
            if kind == "level":
                asked[inputs[0]].add(float(head[0]))
            elif kind == "fdep":
                inputs = head  # the trigger: a dependent is only forced
            if kind != "level":
                for x in set(inputs) & set(asked):
                    asked[x].add(FAILED)
        levelled = {
            inputs[0] for kind, *_, inputs in gates.values() if kind == "level"
        }
        self.leaves = {
            name: sorted(asked[name], reverse=True) if name in levelled else []
            for name in components
        }

    def leaf(self):
        """Every two-state event of the tree: its name, its component and
        the level it is at or below."""
        for name, levels in self.leaves.items():
            for level in levels or [FAILED]:
                yield ((name, level) if levels else name), name, level

    def happens(self, state, gate=None) -> bool:
        """Whether a gate (the top) is in effect with the components at the
        levels of ``state``."""
        state = dict(state)
        while True:
            forced = [
                x
                for kind, *head, inputs in self.gates.values()
                if kind == "fdep" and self._is(state, head[0])
                for x in inputs
                if state[x] != FAILED
            ]
            if not forced:
                return self._is(state, self.top if gate is None else gate)
            state.update(dict.fromkeys(forced, FAILED))

    def _is(self, state, x) -> bool:
        if x in state:
            return state[x] == FAILED
        kind, *head, inputs = self.gates[x]
        if kind == "level":
            return state[inputs[0]] <= head[0]
        down = [self._is(state, y) for y in inputs]
        return {
            "or": any(down),
            "and": all(down),
            "vote": bool(head) and sum(down) >= head[0],
            "not": not down[0],
        }[kind]

    def chance(self, holds, given=None):
        """The probability of the states that ``holds`` is true of, of
        those ``given``."""
        total = part = Fraction(0)
        for state in self.states:
            if given is None or given(state):
                p = math.prod(
                    self.components[name][at] for name, at in state.items()
                )
                total += p
                part += p * bool(holds(state))
        return part / total

    def held(self, at):
        """The probability of the top event with some components held each
        at a level, ``{name: level}``."""
        return self.chance(
            self.happens,
            lambda state: all(state[name] == x for name, x in at.items()),
        )

    def beside(self, name, level):
        """The level a component is at one step before ``level``: the next
        better one that the tree asks about, or else its best."""
        better = [x for x in self.leaves[name] if x > level]
        return min(better) if better else max(self.components[name])

    def cut_sets(self):
        """The minimal cut sets of a tree without NOT gates: the states with
        the top event in effect of which no component can be one step better
        without its ending."""
        out = set()
        steps = {
            name: [max(at), *(self.leaves[name] or [FAILED])]
            for name, at in self.components.items()
        }
        for state in itertools.product(*steps.values()):
            at = dict(zip(steps, state))
            down = [name for name in at if at[name] != steps[name][0]]
            better = [
                {**at, x: steps[x][steps[x].index(at[x]) - 1]} for x in down
            ]
            if self.happens(at) and not any(map(self.happens, better)):
                out.add(
                    frozenset(
                        (x, at[x]) if self.leaves[x] else x for x in down
                    )
                )
        return out

    def tree(self):
        """The tree, as a ``FaultTree`` takes it."""
        return FaultTree(
            self.gates,
            {
                name: (
                    {level: float(p) for level, p in at.items()}
                    if self.leaves[name] or len(at) > 2
                    else float(at[FAILED])
                )
                for name, at in self.components.items()
            },
            top=self.top,
        )


def drawn_tree(rng, negated=False, forced=False, scale=20):
    """A tree of three to five components, some with three or four levels,
    drawn by ``rng``: every level but the best has a chance of up to about
    ``1 / scale`` that of the best."""

    def chances(n):
        cuts = [int(x) for x in rng.integers(1, 20, n)]
        cuts[0] *= scale
        return [Fraction(c, sum(cuts)) for c in cuts]

    components = {}
    for i in range(rng.integers(3, 6)):
        if i < 2 or rng.random() < 0.4:
            levels = [100.0, 60.0, 25.0][: rng.integers(2, 4)] + [0.0]
        else:
            levels = [UP, FAILED]
        components[f"c{i}"] = dict(zip(levels, chances(len(levels))))
    gates, open_ = {}, []
    for name, at in components.items():
        ask = [x for x in list(at)[1:] if UP not in at and rng.random() < 0.7]
        for level in ask:
            gates[f"{name} at {level:g}"] = ("level", level, [name])
            open_.append(f"{name} at {level:g}")
        if not ask or rng.random() < 0.3:
            open_.append(name)
    every = list(open_)
    while len(open_) > 1:
        picked = [
            open_.pop(rng.integers(len(open_)))
            for _ in range(min(rng.integers(2, 4), len(open_)))
        ]
        if rng.random() < 0.4:
            again = every[rng.integers(len(every))]
            if again not in picked:
                picked.append(again)
        kinds = ["or", "and", "vote"] if len(picked) > 2 else ["or", "and"]
        kind = kinds[rng.integers(len(kinds))]
        name = f"g{len(gates)}"
        gates[name] = (kind, 2, picked) if kind == "vote" else (kind, picked)
        if negated and rng.random() < 0.4:
            gates[f"not {name}"] = ("not", [name])
            name = f"not {name}"
        open_.append(name)
    gates["top"] = ("or", open_)
    if forced:
        gates["forced"] = ("fdep", "c2", ["c0", "c1"])
    return Counted(gates, components)


def close(found, right, rounding=0.0):
    """``found`` is ``right`` to its own digits, or, where it is a
    difference of others, to the ``rounding`` of theirs."""
    assert found == pytest.approx(float(right), rel=1e-11, abs=rounding)


SEEDS = range(40)
#: Those of trees without NOT gates.
COHERENT = [seed for seed in SEEDS if seed % 4 != 1]


def of_seed(seed):
    """The drawn tree of a seed: one in four with NOT gates, and one in four
    with an FDEP gate; the chances of the worse levels a tenth or so, or a
    millionth."""
    return drawn_tree(
        np.random.default_rng(seed),
        negated=seed % 4 == 1,
        forced=seed % 4 == 2,
        scale=20 if seed % 3 else 10**6,
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_the_probabilities_are_every_state_s(seed):
    counted = of_seed(seed)
    tree = counted.tree()
    close(tree.top_event_probability(), counted.chance(counted.happens))
    close(tree.sf(), counted.chance(lambda s: not counted.happens(s)))
    gates = tree.gate_probabilities()
    assert set(gates) == {
        g for g, spec in counted.gates.items() if spec[0] != "fdep"
    }
    for gate, found in gates.items():
        close(found, counted.chance(lambda s: counted.happens(s, gate)))
    for state in counted.states:
        reached = [(e, x) for e, x, at in counted.leaf() if state[x] <= at]
        occurred = [event for event, _ in reached]
        assert tree.occurs(occurred) == counted.happens(state)
        # A component's worst level alone says the better ones too.
        worst = {name: event for event, name in reached}
        assert tree.occurs(worst.values()) == counted.happens(state)


@pytest.mark.parametrize("seed", SEEDS)
def test_what_a_level_does_is_every_state_s(seed):
    """The top event given that a component is at a level or worse, and that
    it is better; and by one step of it."""
    counted = of_seed(seed)
    tree, top = counted.tree(), counted.chance(counted.happens)
    given = tree.conditional_probabilities()
    birnbaum = tree.birnbaum_importance()
    names = [event for event, _, _ in counted.leaf()]
    assert set(names) == set(given.given_occurred) == set(birnbaum)
    for event, x, level in counted.leaf():
        occurred, not_occurred = (
            counted.chance(counted.happens, lambda s: (s[x] <= level) == bad)
            for bad in (True, False)
        )
        close(given.given_occurred[event], occurred)
        close(given.given_not_occurred[event], not_occurred)
        step = {x: level}, {x: counted.beside(x, level)}
        apart = counted.held(step[0]) - counted.held(step[1])
        close(birnbaum[event], apart, rounding=1e-15)
        if tree.is_coherent:
            potential = tree.improvement_potential()[event]
            close(potential, top - not_occurred, rounding=1e-15)
            close(tree.risk_achievement_worth()[event], occurred / top)
            worth = tree.risk_reduction_worth()[event]
            close(worth, top / not_occurred if not_occurred else math.inf)


@pytest.mark.parametrize("seed", COHERENT)
def test_the_measures_are_every_state_s(seed):
    counted = of_seed(seed)
    tree, top = counted.tree(), counted.chance(counted.happens)
    leaves = {event: (x, level) for event, x, level in counted.leaf()}
    birnbaum = {
        event: counted.held({x: level})
        - counted.held({x: counted.beside(x, level)})
        for event, (x, level) in leaves.items()
    }
    critical = tree.criticality_importance()
    share = tree.differential_importance()
    for event, (x, level) in leaves.items():
        q = counted.chance(lambda s: s[x] <= level)
        close(critical[event], birnbaum[event] * q / top, rounding=1e-15)
        part = birnbaum[event] / sum(birnbaum.values())
        close(share[event], part, rounding=1e-15)
    # A component's add up to what its never wearing would save.
    for x, at in counted.components.items():
        kept = counted.held({x: max(at)})
        whole = sum(critical[e] for e, (y, _) in leaves.items() if y == x)
        close(whole, 1 - kept / top, rounding=1e-15)
    joint = tree.joint_importance()
    for (one, two), found in joint.items():
        (x, a), (y, b) = leaves[one], leaves[two]
        if x == y:
            assert found == 0.0
            continue
        both, first, second, none = (
            counted.held({x: a_, y: b_})
            for a_, b_ in itertools.product(
                (a, counted.beside(x, a)), (b, counted.beside(y, b))
            )
        )
        # (In the probability that the system works, as a diagram's.)
        close(found, first + second - both - none, rounding=1e-15)


@pytest.mark.parametrize("seed", COHERENT)
def test_the_cut_sets_are_every_state_s(seed):
    counted = of_seed(seed)
    tree, top = counted.tree(), counted.chance(counted.happens)
    leaves = {event: (x, level) for event, x, level in counted.leaf()}
    sets = counted.cut_sets()
    assert set(tree.minimal_cut_sets()) == sets
    fewest = min(map(len, sets))
    assert set(tree.minimal_cut_sets(max_order=fewest)) == {
        s for s in sets if len(s) == fewest
    }

    def occurs(cut, state):
        return all(state[leaves[e][0]] <= leaves[e][1] for e in cut)

    for cut, chance in tree.ranked_cut_sets():
        close(chance, counted.chance(lambda s: occurs(cut, s)))
    exact = tree.fussell_vesely()
    rare = tree.fussell_vesely(method="rare_event")
    for event, (x, level) in leaves.items():
        # The cut sets that hold the component at the level or worse.
        held = [
            cut
            for cut in sets
            if any(leaves[e][0] == x and leaves[e][1] <= level for e in cut)
        ]
        found = counted.chance(lambda s: any(occurs(c, s) for c in held))
        close(exact[event], found / top)
        added = sum(counted.chance(lambda s: occurs(c, s)) for c in held)
        close(rare[event], added / top)


@pytest.mark.parametrize("seed", COHERENT[:12])
def test_the_gates_alone_give_the_structural_importance(seed):
    """Every state that the tree tells apart as likely as the others."""
    counted = of_seed(seed)
    even = Counted(
        counted.gates,
        {
            x: dict.fromkeys(
                [max(at), *(counted.leaves[x] or [FAILED])],
                Fraction(1, 1 + len(counted.leaves[x] or [FAILED])),
            )
            for x, at in counted.components.items()
        },
    )
    found = counted.tree().structural_importance()
    for event, x, level in even.leaf():
        step = {x: level}, {x: even.beside(x, level)}
        close(found[event], even.held(step[0]) - even.held(step[1]))


def test_an_impossible_level_is_taken_as_held():
    """A component that never wears: given that it has, it is just there."""
    pump = {100: Fraction(9, 10), 60: Fraction(0), 0: Fraction(1, 10)}
    gates = {
        "top": ("or", ["low and peak", "pump"]),
        "low and peak": ("and", ["low", "peak"]),
        "low": ("level", 60, ["pump"]),
    }
    peak = Fraction(1, 5)
    counted = Counted(gates, {"pump": pump, "peak": {UP: 1 - peak, 0.0: peak}})
    tree = counted.tree()
    close(tree.top_event_probability(), Fraction(1, 10))
    # At 60 or worse is at 0; exactly at 60, only the peak stops the flow.
    given = tree.conditional_probabilities()
    close(given.given_occurred["pump", 60.0], 1)
    close(given.given_not_occurred["pump", 60.0], 0)
    birnbaum = tree.birnbaum_importance()
    close(birnbaum["pump", 60.0], peak)
    close(birnbaum["pump", 0.0], 1 - peak)
    # One that is always worn: better than that, it is new.
    pump = {100: Fraction(0), 60: Fraction(1), 0: Fraction(0)}
    counted = Counted(gates, {"pump": pump, "peak": {UP: 1 - peak, 0.0: peak}})
    given = counted.tree().conditional_probabilities()
    close(given.top, peak)
    close(given.given_occurred["pump", 60.0], peak)
    close(given.given_not_occurred["pump", 60.0], 0)
    close(given.given_occurred["pump", 0.0], 1)
    close(given.given_not_occurred["pump", 0.0], peak)


def test_a_rare_level_and_a_rare_good_one_keep_their_digits():
    """Each side of a component's levels is the sum of its own."""
    rare = {100: 1.0, 60: 3e-13, 0: 1e-17}
    gates = {"top": ("and", ["low", "b"]), "low": ("level", 60, ["pump"])}
    tree = FaultTree(gates, {"pump": rare, "b": 1e-3})
    right = Fraction(1e-3) * (Fraction(3e-13) + Fraction(1e-17))
    close(tree.top_event_probability(), right)
    tree = FaultTree(
        {"top": ("level", 60, ["pump"])}, {"pump": {100: 4e-15, 60: 1.0}}
    )
    close(tree.sf(), Fraction(4e-15))
    # One that has almost surely failed: that it is not yet, new or worn.
    gates = {
        "top": ("or", ["pump", "low and peak"]),
        "low and peak": ("and", ["low", "peak"]),
        "low": ("level", 60, ["pump"]),
    }
    spent = {100: 4e-20, 60: 6e-18, 0: 1.0}
    tree = FaultTree(gates, {"pump": spent, "peak": 0.25})
    close(tree.sf(), Fraction(4e-20) + Fraction(6e-18) * Fraction(3, 4))


# -- levels over time ---------------------------------------------------------

PUMP = {"good": 100, "worn": 60, "failed": 0}
#: A pump that wears and then fails, one that may fail as it is, and both
#: with some back in service worn.
MOVES = {
    "wears": {("good", "worn"): 2e-3, ("worn", "failed"): 5e-3},
    "or fails": {
        ("good", "worn"): 2e-3,
        ("worn", "failed"): 5e-3,
        ("good", "failed"): 1e-3,
    },
}
GATES = {
    "top": ("or", ["low and peak", "no pump", "valve"]),
    "low and peak": ("and", ["low", "peak"]),
    "low": ("level", 60, ["pump"]),
    "no pump": ("and", ["pump", "spare"]),
}
T = np.array([0.0, 3.0, 40.0, 250.0, 900.0, 4000.0])


def flows(states, rates):
    """The generator of a chain over ``states``."""
    flow = np.zeros((len(states), len(states)))
    for (a, b), rate in rates.items():
        flow[states.index(a), states.index(b)] += rate
    return flow - np.diag(flow.sum(axis=1))


class Together:
    """The chain of a pump of three states, and a valve and a spare pump of
    two, written out: what the tree of ``GATES`` says of it, with the peak
    there with the chance ``peak``."""

    def __init__(self, pump, valve, spare, peak):
        parts = [
            flows([*PUMP], pump),
            flows(["up", "down"], valve),
            flows(["up", "down"], spare),
        ]
        sizes = [len(part) for part in parts]
        self.flow = np.zeros((math.prod(sizes),) * 2)
        for i, part in enumerate(parts):
            sides = [np.eye(n) for n in sizes]
            sides[i] = part
            self.flow += np.kron(np.kron(sides[0], sides[1]), sides[2])
        self.peak = peak
        states = [*itertools.product(PUMP, ["up", "down"], ["up", "down"])]
        self.on = np.array(
            [
                [
                    (pump != "good" and at_peak)
                    or (pump == "failed" and spare == "down")
                    or valve == "down"
                    for pump, valve, spare in states
                ]
                for at_peak in (True, False)
            ],
            dtype=float,
        )

    def at(self, t):
        start = np.eye(len(self.flow))[0]
        return start @ scipy.linalg.expm(self.flow * t)

    def values(self, now):
        """How likely the top event is, and how often it comes into effect,
        with the states as likely as ``now`` says."""
        comes = [self.flow @ on * (1 - on) for on in self.on]
        shares = np.array([self.peak, 1 - self.peak])
        return shares @ self.on @ now, shares @ np.array(comes) @ now

    def steady(self):
        size = len(self.flow)
        return np.linalg.lstsq(
            np.vstack((self.flow.T, np.ones(size))),
            np.eye(size + 1)[size],
            rcond=None,
        )[0]


@pytest.mark.parametrize("moves", MOVES)
def test_a_repaired_pump_against_the_chain_written_out(moves):
    back = {("failed", "good"): 0.03, ("failed", "worn"): 0.01}
    rates = {**MOVES[moves], **back}
    system = Together(
        rates,
        {("up", "down"): 1e-4, ("down", "up"): 0.05},
        {("up", "down"): 4e-3, ("down", "up"): 0.02},
        0.2,
    )
    tree = FaultTree(
        GATES,
        {
            "pump": MarkovComponent([*PUMP], rates, capacity=PUMP),
            "peak": 0.2,
            "valve": {"reliability": E([1e-4]), "repairability": E([0.05])},
            "spare": {"reliability": E([4e-3]), "repairability": E([0.02])},
        },
    )
    chance, often = np.transpose([system.values(system.at(t)) for t in T])
    np.testing.assert_allclose(tree.point_unavailability(T), chance, 1e-9)
    np.testing.assert_allclose(tree.failure_frequency(T), often, 1e-9)
    chance, often = system.values(system.steady())
    assert tree.mean_unavailability() == pytest.approx(chance, rel=1e-9)
    assert tree.system_failure_frequency() == pytest.approx(often, rel=1e-9)
    fine = np.linspace(0.0, 900.0, 901)
    often = [system.values(system.at(t))[1] for t in fine]
    counted = scipy.integrate.simpson(often, x=fine)
    assert tree.expected_failures(900.0) == pytest.approx(counted, rel=1e-6)


@pytest.mark.parametrize("moves", MOVES)
def test_a_pump_that_is_not_repaired_against_the_chain_written_out(moves):
    system = Together(
        MOVES[moves], {("up", "down"): 1e-4}, {("up", "down"): 4e-3}, 0.2
    )
    tree = FaultTree(
        GATES,
        {
            "pump": MarkovComponent([*PUMP], MOVES[moves], capacity=PUMP),
            "peak": 0.2,
            "valve": E([1e-4]),
            "spare": E([4e-3]),
        },
    )
    chance, often = np.transpose([system.values(system.at(t)) for t in T])
    np.testing.assert_allclose(tree.ff(T), chance, 1e-9, atol=1e-15)
    np.testing.assert_allclose(tree.sf(T), 1 - chance, 1e-9)
    np.testing.assert_allclose(
        tree.hf(T[1:]), (often / (1 - chance))[1:], 1e-6
    )
    # Its mean life: the time in the states without the top event.
    shares, mean = (system.peak, 1 - system.peak), 0.0
    for share, on in zip(shares, system.on):
        up = on == 0.0
        among = system.flow[np.ix_(up, up)]
        mean += share * np.linalg.solve(-among, np.ones(up.sum()))[0]
    assert tree.mean() == pytest.approx(mean, rel=1e-9)


def test_a_degrading_pump_against_its_stages():
    """Exponential stages, in closed form; new, and then repaired."""
    a, b, t = 2e-3, 5e-3, T[1:]
    pump = DegradingNode([(100, E([a])), (60, E([b]))])
    tree = FaultTree({"low": ("level", 60, ["pump"])}, {"pump": pump})
    np.testing.assert_allclose(tree.ff(t), -np.expm1(-a * t), 1e-12)
    tree = FaultTree({"none": ("level", 0, ["pump"])}, {"pump": pump})
    failed = 1 - (b * np.exp(-a * t) - a * np.exp(-b * t)) / (b - a)
    np.testing.assert_allclose(tree.ff(t)[1:], failed[1:], 1e-3)
    # In the long run each stage and the repair have their mean's share.
    spec = {"reliability": pump, "repairability": W([30.0, 2.0])}
    means = np.array([1 / a, 1 / b, W([30.0, 2.0]).mean()])
    for level, share in (60, means[1:].sum()), (0, means[2]):
        tree = FaultTree({"top": ("level", level, ["pump"])}, {"pump": spec})
        down = share / means.sum()
        assert tree.mean_unavailability() == pytest.approx(down, rel=1e-6)
        often = 1 / means.sum()
        assert tree.system_failure_frequency() == pytest.approx(often)


def test_a_pump_of_fixed_stages_by_hand():
    """100 h good, 50 h worn, 20 h worse, 10 h under repair, over and
    over."""
    fixed = surv.ExactEventTime.from_params
    stages = [(100, fixed(100.0)), (60, fixed(50.0)), (30, fixed(20.0))]
    pump = {
        "reliability": DegradingNode(stages),
        "repairability": fixed(10.0),
    }
    tree = FaultTree(
        {
            "top": ("or", ["low and peak", "worse and warm", "pump"]),
            "low and peak": ("and", ["low", "peak"]),
            "low": ("level", 60, ["pump"]),
            "worse and warm": ("and", ["worse", "warm"]),
            "worse": ("level", 30, ["pump"]),
        },
        {"pump": pump, "peak": 0.2, "warm": 0.5},
    )
    t = [50.0, 120.0, 160.0, 175.0, 230.0, 320.0, 340.0, 355.0]
    right = 2 * [0.0, 0.2, 1 - 0.8 * 0.5, 1.0]
    np.testing.assert_allclose(tree.point_unavailability(t), right, atol=1e-9)
    down = (0.2 * 50 + 0.6 * 20 + 10) / 180
    assert tree.mean_unavailability() == pytest.approx(down, rel=1e-6)
    # It comes into effect once a cycle, as the pump wears or as it fails.
    assert tree.system_failure_frequency() == pytest.approx(1 / 180, rel=1e-6)


def test_a_valve_that_fails_for_good_in_two_ways():
    """It is cleaned while it is worn, and never restored once it has
    failed: its chain, written out."""
    states = {"open": 100, "worn": 60, "shut": 0, "part open": 0}
    rates = {
        ("open", "worn"): 2e-3,
        ("worn", "open"): 5e-2,
        ("worn", "shut"): 3e-3,
        ("worn", "part open"): 2e-3,
    }
    tree = FaultTree(
        {
            "top": ("or", ["low and peak", "valve"]),
            "low and peak": ("and", ["low", "peak"]),
            "low": ("level", 60, ["valve"]),
        },
        {
            "valve": MarkovComponent([*states], rates, capacity=states),
            "peak": 0.2,
        },
    )
    flow = flows([*states], rates)
    for t in T:
        at = scipy.linalg.expm(flow * t)[0]
        right = 0.2 * at[1] + at[2] + at[3]
        assert tree.point_unavailability(t) == pytest.approx(right, rel=1e-11)


# -- the rest of the tree -----------------------------------------------------


def test_a_rate_s_sensitivity_is_its_slope():
    """In every level that it moves."""
    rates = MOVES["or fails"]

    def tree_of(rates):
        return FaultTree(
            GATES,
            {
                "pump": MarkovComponent([*PUMP], rates, capacity=PUMP),
                "peak": 0.2,
                "valve": E([1e-4]),
                "spare": E([4e-3]),
            },
        )

    tree, t = tree_of(rates), 300.0
    slopes = tree.parameter_sensitivity(t)["pump"]
    assert len(slopes) == 3
    for (a, b), rate in rates.items():
        step = 1e-4 * rate
        above, below = (
            tree_of({**rates, (a, b): rate + move}).sf(t)
            for move in (step, -step)
        )
        slope = (above - below) / (2 * step)
        assert slopes[f"rate:{a}->{b}"] == pytest.approx(slope, rel=1e-5)
    # And a lever is one of the component's own rates.
    (lever,) = [x for x in tree.levers() if x.name == "rate:good->worn"]
    assert (lever.key, lever.value) == ("pump", 2e-3)
    moved = tree.with_levers({lever: 1e-3})
    right = tree_of({**rates, ("good", "worn"): 1e-3})
    close(moved.sf(t), right.sf(t))


def models():
    """A pump in each way that gives it levels."""
    stages = DegradingNode([(100, W([500.0, 2.0])), (60, E([5e-3]))])
    repaired = {"reliability": stages, "repairability": E([0.04])}
    back = {**MOVES["wears"], ("failed", "good"): 0.03}
    return {
        "chances": {100: 0.9, 60: 0.07, 0: 0.03},
        "no limit": {math.inf: 0.9, 60: 0.07, 0: 0.03},
        "stages": stages,
        "repaired stages": repaired,
        "chain": MarkovComponent([*PUMP], MOVES["wears"], capacity=PUMP),
        "repaired chain": MarkovComponent([*PUMP], back, capacity=PUMP),
    }


@pytest.mark.parametrize("kind", models())
def test_a_tree_with_levels_saves(kind):
    pump, t = models()[kind], np.array([100.0, 700.0])
    tree = FaultTree(
        GATES, {"pump": pump, "peak": 0.2, "valve": 0.01, "spare": 0.1}
    )
    saved = json.loads(json.dumps(tree.to_dict()))
    assert saved["version"] == 4
    again = FaultTree.from_dict(saved)
    assert again.gates == tree.gates
    assert again.gates["low"] == ("level", 60.0, ["pump"])
    np.testing.assert_array_equal(
        again.top_event_probability(t), tree.top_event_probability(t)
    )
    assert again.to_dict() == tree.to_dict()
    # An earlier release says that it cannot read it, rather than misread it.
    with pytest.raises(ValueError, match="later version"):
        FaultTree.from_dict({**saved, "version": 5})


def test_a_component_given_by_its_levels_without_a_level_gate():
    """It has occurred once it has failed, as any event."""
    pump = {100: 0.9, 60: 0.07, 0: 0.03}
    gates = {"top": ("or", ["pump", "valve"])}
    tree = FaultTree(gates, {"pump": pump, "valve": 0.01})
    plain = FaultTree(gates, {"pump": 0.03, "valve": 0.01})
    assert tree.events["pump"] == pump
    close(tree.top_event_probability(), plain.top_event_probability())
    close(tree.to_rbd().sf(), plain.to_rbd().sf())
    assert tree.to_open_psa() == plain.to_open_psa()
    assert tree.levers() == plain.levers()
    tree = EventTree(0.1, [("flow", tree), ("again", tree)])
    found = tree.outcome_frequencies().frequencies["failure", "failure"]
    close(found, 0.1 * 0.0397)
    # Under a dynamic gate too.
    gates = {"top": ("spare", ["pump", "spare"])}
    drawn, right = (
        FaultTree(gates, {"pump": p, "spare": E([0.01])}).ff([10.0, 90.0])
        for p in (pump, 0.03)
    )
    np.testing.assert_array_equal(drawn, right)
    # And it is saved in the later form, which has a place for it.
    saved = tree.headings["flow"].to_dict()
    assert saved["version"] == 4
    assert FaultTree.from_dict(saved).events["pump"] == pump


def of_level(level=60, pump=None, **more):
    """A tree of a level gate alone."""
    pump = models()["chances"] if pump is None else pump
    return FaultTree(
        {"top": ("level", level, ["pump"])}, {"pump": pump}, **more
    )


@pytest.mark.parametrize(
    "gate, message",
    [
        (("level", ["pump"]), r"\('level', level, \[event\]\)"),
        (("level", "low", ["pump"]), "level must be a number.*'low'"),
        (("level", -1, ["pump"]), "level must be a number.*-1"),
        (("level", math.nan, ["pump"]), "level must be a number.*nan"),
        (("level", True, ["pump"]), "level must be a number.*True"),
        (("level", 60, ["pump", "b"]), "asks about one event's component"),
        (("level", 60, ["valves"]), "'valves' is a gate"),
        (("level", 60, ["b"]), "'b' has no levels for a level gate"),
        (("level", 50, ["pump"]), "no level 50 below.*one of 60, 0"),
        (("level", 100, ["pump"]), "no level 100 below.*one of 60, 0"),
    ],
)
def test_what_a_level_gate_takes(gate, message):
    with pytest.raises(ValueError, match=message):
        FaultTree(
            {
                "top": ("or", ["asked", "valves"]),
                "valves": ("or", ["b"]),
                "asked": gate,
            },
            {"pump": models()["chances"], "b": 0.1},
        )


@pytest.mark.parametrize(
    "pump, message",
    [
        ({100: 0.9, 60: 0.2}, "must add up to 1.*1.1"),
        (
            {100: 0.9, 60: -0.1, 0: 0.2},
            r"level 60 must be.*\[0, 1\], got -0.1",
        ),
        ({100: 0.9, 60: "x", 0: 0.1}, r"level 60 must be.*\[0, 1\], got 'x'"),
        ({100: 0.9, -60: 0.1}, "a level must be 0.*-60"),
        ({math.nan: 0.9, 60: 0.1}, "a level must be 0.*nan"),
        (MarkovComponent([*PUMP], MOVES["wears"], up=["good"]), "no levels"),
        ({"reliability": E([1.0]), "repairability": E([1.0])}, "no levels"),
    ],
)
def test_what_gives_a_component_levels(pump, message):
    with pytest.raises(ValueError, match=message):
        of_level(pump=pump)


def test_what_a_tree_with_levels_refuses():
    gates = {"top": ("and", ["low", "b", "c"]), "low": ("level", 60, ["pump"])}
    events = {"pump": models()["chances"], "b": 0.1, "c": 0.1}
    group = CCFGroup(["b", "c"], BetaFactor(0.1))
    with pytest.raises(
        NotImplementedError, match="common-cause groups.*write"
    ):
        FaultTree(gates, events, ccf_groups=[group])
    with pytest.raises(NotImplementedError, match="an uncertainty.*build a"):
        FaultTree(
            gates,
            events,
            uncertainty={"b": {"p": surv.Beta.from_params([1, 9])}},
        )
    spares = {**gates, "none": ("spare", ["b", "c"])}
    spares["top"] = ("and", ["low", "none"])
    with pytest.raises(NotImplementedError, match="dynamic gates.*ask a tree"):
        FaultTree(spares, events)
    with pytest.raises(NotImplementedError, match="repair_crews.*leave"):
        of_level(pump=models()["repaired stages"], repair_crews=1)
    tested = {**models()["repaired stages"], "inspection": {"interval": 100.0}}
    for level in 60, 0:
        with pytest.raises(NotImplementedError, match="found by tests"):
            of_level(level, tested)
    rises = DegradingNode([(60, E([1.0])), (100, E([1.0]))])
    with pytest.raises(NotImplementedError, match="MarkovComponent"):
        of_level(pump=rises)
    tree = of_level()
    for name, arguments in {
        "to_rbd": (),
        "to_open_psa": (),
        "random": (3,),
        "minimal_path_sets": (),
        "sf_uncertainty": (1.0, {}),
    }.items():
        with pytest.raises(NotImplementedError, match="level gates"):
            getattr(tree, name)(*arguments)
    with pytest.raises(NotImplementedError, match="Leave fv_type out"):
        tree.fussell_vesely(fv_type="p")
    repaired = of_level(pump=models()["repaired stages"])
    with pytest.raises(NotImplementedError, match="with each number moved"):
        repaired.parameter_sensitivity(1.0)
    with pytest.raises(NotImplementedError, match="Heading 'flow'.*level gat"):
        EventTree(0.1, [("flow", tree)])
    with pytest.raises(ValueError, match=r"level it is at.*\('pump', 60.0\)"):
        tree.occurs(["pump"])
    with pytest.raises(ValueError, match="rename the gate"):
        FaultTree(
            {("pump", 60.0): ("level", 60, ["pump"])},
            {"pump": models()["chances"]},
        )
