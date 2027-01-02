"""Availability where components whose lives or repairs are of any kind share
repair crews, fail together or wear one another (``_worn_chain``): in the long
run against closed forms, and over time and from given states against the exact
chain of times that are made of stages (which the solver is not told of), the
exponential chains, and the simulation."""

import itertools
import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm

from repyability import (
    BetaFactor,
    Cascade,
    CCFGroup,
    FunctionalDependency,
    NodeState,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import (
    _any_lives,
    _crews,
    _first_failure,
    _tied_chain,
    _worn_chain,
)
from repyability.rbd._exponentials import exponentials, time_of

E = surv.Exponential.from_params
W = surv.Weibull.from_params
G = surv.Gamma.from_params
LN = surv.LogNormal.from_params
FIXED = surv.ExactEventTime.from_params

#: What the accuracy standard promises.
WITHIN = 1e-3


def spec(life, repair, **more):
    return {"reliability": life, "repairability": repair, **more}


def beside(units, needed=1, **options):
    """Units in parallel (``a``, ``b``, ...), so many of them needed."""
    names = "abcde"[: len(units)]
    return RepairableRBD(
        [("s", n) for n in names] + [(n, "t") for n in names],
        dict(zip(names, units)),
        k={"t": needed} if needed > 1 else None,
        **options,
    )


def told_apart(monkeypatch):
    """Have no two components counted together."""
    monkeypatch.setattr(
        _first_failure,
        "alike_to",
        lambda rbd, nodes, *args, **kwargs: list(range(len(nodes))),
    )


def over_time(rbd, x, **given):
    """The values over time that an analysis is made of."""
    events = rbd.expected_events(float(x[-1]), **given)
    return np.concatenate(
        [
            rbd.point_unavailability(x, **given),
            rbd.failure_frequency(x[1:], **given),
            [events.system_failures, *events.node_failures.values()],
            [*events.node_downtime.values()],
            [rbd.mission_unavailability(float(x[-1]), **given)],
        ]
    )


def long_run(rbd):
    """Those in the long run."""
    nodes = sorted(rbd.components)
    shares = rbd.barlow_proschan_importance()
    return np.array(
        [rbd.mean_unavailability(), rbd.system_failure_frequency()]
        + [rbd.node_availability()[n] for n in nodes]
        + [rbd.birnbaum_importance()[n] for n in nodes]
        + [shares[n] for n in nodes]
    )


# -- in the long run ---------------------------------------------------------

REPAIRS = {
    "a gamma": G([2.5, 0.25]),
    "a log-normal": LN([2.0, 0.8]),
    "a Weibull": W([9.0, 3.0]),
    "falling": W([5.0, 0.7]),
}


@pytest.mark.parametrize("repair", REPAIRS.values(), ids=REPAIRS)
def test_one_crew_and_repairs_of_any_kind(repair):
    """Two alike units of exponential lives in parallel, one crew. Each
    repair starts with the other unit up and as good as new, so the cycle from
    one start to the next is a repair ``R``, and the time to the next failure
    of the two where the other outlasts it, as it does with chance ``L = E[
    exp(-rate R)]``. Both are down for ``R`` less the other's life, where it
    is longer: ``E[R] - (1 - L) / rate`` on average."""
    rate = 0.02
    unit = spec(E([rate]), repair)
    mean = float(repair.mean())
    lasts = quad(
        lambda q: math.exp(-rate * float(repair.qf(q))), 0, 1, epsabs=1e-12
    )[0]
    cycle = mean + lasts / (2 * rate)
    rbd = beside([unit, unit], repair_crews=1)
    assert rbd.mean_unavailability() == pytest.approx(
        (mean - (1 - lasts) / rate) / cycle, rel=WITHIN
    )
    # The pair fails once a cycle where the other does not outlast the repair.
    assert rbd.system_failure_frequency() == pytest.approx(
        (1 - lasts) / cycle, rel=WITHIN
    )
    assert rbd.analysis_routes()["mean_unavailability"].route == "numerical"


def test_an_instant_repair_while_the_other_is_down_is_a_failure():
    """``a``, which wears three times as fast while ``b`` is down, is renewed
    at once each time it fails: the pair is then down for no time, and has
    failed."""
    mends = LN([2.0, 0.8])
    rbd = beside(
        [spec(E([0.01]), "instant"), spec(E([0.02]), mends)],
        dependencies=[Cascade("b", ["a"], 3.0)],
    )
    down = float(mends.mean()) / (50 + float(mends.mean()))
    assert rbd.mean_unavailability() == pytest.approx(0.0, abs=1e-15)
    assert rbd.system_failure_frequency() == pytest.approx(
        0.03 * down, rel=WITHIN
    )


def test_a_part_that_may_never_fail_is_one_that_does_not_in_the_end():
    lasting = W([500.0, 1.5], lfp_p=0.7)
    one = spec(lasting, LN([2.0, 0.8]))
    other = spec(W([300.0, 2.0]), LN([2.0, 0.8]))
    rbd = beside([one, other], repair_crews=1)
    alone = beside([other]).mean_unavailability()
    assert rbd.node_availability()["a"] == pytest.approx(1.0, abs=1e-12)
    assert 1 - rbd.node_availability()["b"] == pytest.approx(alone, rel=WITHIN)
    assert rbd.mean_unavailability() == pytest.approx(0.0, abs=1e-12)
    # Held up, the other leaves it alone with the crew.
    assert rbd.birnbaum_importance()["b"] == pytest.approx(0.0, abs=1e-12)


# -- against every state of times made of stages -----------------------------


class Stages:
    """Every state of ``count`` alike units whose lives pass ``stages[0]``
    stages at ``rates[0]`` each, and their repairs ``stages[1]`` at
    ``rates[1]``, worked on by so many ``crews`` in the order that they fail;
    a life goes ``faster`` for each other unit that is down, and shocks at
    the rate ``struck`` fail all that are up. Written out here from the
    guide's words."""

    def __init__(
        self, count, rates, stages, crews, faster=1.0, struck=0.0, needed=1
    ):
        self.rates, self.stages, self.crews = rates, stages, crews
        self.count, self.needed = count, needed
        new = (("up", 0),) * count, ()
        index, moves, todo = {new: 0}, [], [new]
        while todo:
            units, queue = state = todo.pop()
            down = sum(kind != "up" for kind, _ in units)
            steps = []
            for i, (kind, stage) in enumerate(units):
                if kind == "up":
                    rate = rates[0] * faster**down
                    if stage + 1 < stages[0]:
                        steps.append(
                            (rate, self.put(units, i, "up", stage + 1), queue)
                        )
                    else:
                        steps.append((rate, *self.failed(units, queue, [i])))
                elif kind == "in repair":
                    if stage + 1 < stages[1]:
                        after = self.put(units, i, kind, stage + 1), queue
                    else:
                        after = self.put(units, i, "up", 0), queue
                        if queue:
                            after = (
                                self.put(after[0], queue[0], kind, 0),
                                queue[1:],
                            )
                    steps.append((rates[1], *after))
            up = [i for i, (kind, _) in enumerate(units) if kind == "up"]
            if struck and up:
                steps.append((struck, *self.failed(units, queue, up)))
            for rate, *after in steps:
                after = tuple(after)
                if after not in index:
                    index[after] = len(index)
                    todo.append(after)
                moves.append((index[state], index[after], rate))
        self.index = index
        size = len(index)
        self.generator = np.zeros((size, size))
        self.fails = np.zeros((count + 1, size))
        states = list(index)
        works = np.array([self.works(units) for units, _ in states])
        for a, b, rate in moves:
            self.generator[a, b] += rate
            self.generator[a, a] -= rate
            self.fails[0, a] += rate * (works[a] and not works[b])
            for i in range(count):
                ups = [states[k][0][i][0] == "up" for k in (a, b)]
                self.fails[i + 1, a] += rate * (ups == [True, False])
        self.down = np.array(
            [~works]
            + [[u[i][0] != "up" for u, _ in states] for i in range(count)],
            dtype=float,
        )

    @staticmethod
    def put(units, i, kind, stage):
        return units[:i] + ((kind, stage),) + units[i + 1 :]

    def failed(self, units, queue, which):
        for i in which:
            busy = sum(kind == "in repair" for kind, _ in units)
            if busy < self.crews:
                units = self.put(units, i, "in repair", 0)
            else:
                units, queue = self.put(units, i, "waits", 0), (*queue, i)
        return units, queue

    def works(self, units):
        return sum(kind == "up" for kind, _ in units) >= self.needed

    def start(self, *units):
        """The chances of the states where each unit starts as given:
        ``(kind, how long it has gone on)``."""
        out = np.zeros(len(self.index))
        for stages in itertools.product(*map(range, [max(self.stages)] * 9)):
            stages = stages[: self.count]
            state = tuple(zip([kind for kind, _ in units], stages)), ()
            if state not in self.index:
                continue
            chance = 1.0
            for (kind, age), stage in zip(units, stages):
                k = 0 if kind == "up" else 1
                each = [
                    (self.rates[k] * age) ** s / math.factorial(s)
                    for s in range(self.stages[k])
                ]
                chance *= each[stage] / sum(each)
            out[self.index[state]] = chance
        return out

    def long_run(self):
        """``long_run``'s first values."""
        size = len(self.index)
        sums = np.vstack([self.generator.T, np.ones(size)])
        chance = np.linalg.lstsq(sums, np.append(np.zeros(size), 1.0))[0]
        return np.array(
            [
                self.down[0] @ chance,
                self.fails[0] @ chance,
                *(1 - self.down[1:] @ chance),
            ]
        )

    def over_time(self, x, start):
        """What ``over_time`` gives."""
        size = len(start)
        at = [start @ expm(self.generator * t) for t in x]
        both = np.zeros((2 * size, 2 * size))
        both[:size, :size] = self.generator
        both[:size, size:] = np.eye(size)
        spent = start @ expm(both * x[-1])[:size, size:]
        return np.concatenate(
            [
                [self.down[0] @ each for each in at],
                [self.fails[0] @ each for each in at[1:]],
                self.fails @ spent,
                self.down[1:] @ spent,
                [self.down[0] @ spent / x[-1]],
            ]
        )


def unsaid(rate, stages):
    """A time of so many stages, as a mixture of two that are the same,
    which does not say so."""
    return surv.MixtureModel.from_params(
        surv.Gamma, [[stages, rate]] * 2, [0.5, 0.5]
    )


COUPLED = {
    "one crew": (2, 1, {"crews": 1}),
    "one crew, two needed of three": (3, 2, {"crews": 1}),
    "two crews for three": (3, 1, {"crews": 2}),
    "a shared load": (2, 1, {"faster": 2.5}),
    "a shared load and one crew": (2, 1, {"crews": 1, "faster": 2.5}),
    "shocks": (2, 1, {"struck": 2e-3}),
    "shocks and one crew": (3, 2, {"crews": 1, "struck": 2e-3}),
}
#: How they start: new, or each unit's state and how long it has been in it.
STARTS = {
    "new": None,
    "aged": (("up", 30.0), ("up", 90.0)),
    "one down": (("in repair", 7.0), ("up", 40.0)),
}


def in_stages(coupled):
    """Lives of two stages and repairs of three, that the solver is told of
    as times of any kind: the diagram, and every state of it."""
    count, needed, more = COUPLED[coupled]
    rates, stages = (0.02, 0.3), (2, 3)
    unit = spec(unsaid(rates[0], stages[0]), unsaid(rates[1], stages[1]))
    names = "abc"[:count]
    options = {}
    if "crews" in more:
        options["repair_crews"] = more["crews"]
    if "faster" in more:
        options["dependencies"] = [
            Cascade(a, [b], more["faster"])
            for a, b in itertools.permutations(names, 2)
        ]
    if "struck" in more:
        options["ccf_groups"] = [CCFGroup([*names], Shocks(more["struck"]))]
    return beside([unit] * count, needed, **options), Stages(
        count, rates, stages, needed=needed, **{"crews": count, **more}
    )


@pytest.mark.parametrize("coupled", COUPLED)
def test_against_every_state(coupled):
    """In the long run, over time, and from given states."""
    rbd, chain = in_stages(coupled)
    count, right = chain.count, chain.long_run()
    np.testing.assert_allclose(
        long_run(rbd)[: len(right)], right, rtol=3e-4, atol=0
    )
    x = np.array([0.0, 2.0, 15.0, 60.0, 150.0, 400.0])
    for how, units in STARTS.items():
        given = {}
        if units is not None:
            units = units + (("up", 0.0),) * (count - 2)
            given["state"] = {
                name: (
                    NodeState(age=long)
                    if kind == "up"
                    else NodeState(alive=False, down_for=long)
                )
                for name, (kind, long) in zip("abc", units)
            }
        start = chain.start(*(units or (("up", 0.0),) * count))
        np.testing.assert_allclose(
            over_time(rbd, x, **given),
            chain.over_time(x, start),
            rtol=WITHIN,
            atol=1e-12,
            err_msg=how,
        )


def test_each_level_is_closer(monkeypatch):
    """Two levels that agree say how close the second is, as it is off by
    less than they differ by; and each is as close as it says (``tol``)."""
    rights, levels = [], _any_lives.LEVELS[:3]
    got = []
    for level in levels:
        monkeypatch.setattr(
            _any_lives,
            "settled",
            lambda value, rtol, size, level=level: value(level)[0],
        )
        rbd, chain = in_stages("a shared load and one crew")
        x = np.array([0.0, 2.0, 15.0, 60.0, 150.0])
        right = chain.long_run()
        started = chain.over_time(x, chain.start(*(("up", 0.0),) * 2))
        rights.append(np.append(right, started[1:]))
        got.append(
            np.append(long_run(rbd)[: len(right)], over_time(rbd, x)[1:])
        )
    off = [np.abs(g / r - 1).max() for g, r in zip(got, rights)]
    assert off[0] < 1e-4 and off[1] < off[0] / 2 and off[2] < off[1]
    for k, level in enumerate(levels):
        assert off[k] < level.tol
        if k:
            assert off[k] < np.abs(got[k] / got[k - 1] - 1).max()


def test_a_value_is_the_same_whatever_else_is_asked():
    """The values at a time do not turn on which others are asked for."""
    unit = spec(W([500.0, 2.0]), LN([2.0, 0.6]))
    asked = np.array([1e-9, 3.0, 70.0, 900.0])
    alone = [
        beside([unit] * 2, repair_crews=1).point_unavailability([t])[0]
        for t in asked
    ]
    got = beside([unit] * 2, repair_crews=1).point_unavailability(
        np.append(asked, [1e-3, 5e4])
    )
    np.testing.assert_allclose(got[:4], alone, rtol=1e-9)


#: Exponential parts, which have an exact chain of their own.
EXACT = {
    "one crew": {"repair_crews": 1},
    "one crew, in turn": {"repair_crews": 1, "ordered": True},
    "a cascade": {"dependencies": [Cascade("a", ["b", "c"], 4.0)]},
    "a supply that stops them": {
        "dependencies": [FunctionalDependency("a", ["b", "c"], "stops")]
    },
    "a supply that fails them, one crew": {
        "dependencies": [FunctionalDependency("a", ["b", "c"], "fails")],
        "repair_crews": 1,
    },
}


@pytest.mark.parametrize("kind", EXACT)
def test_exponential_parts_as_by_their_own_chain(kind, monkeypatch):
    """Parts of constant rates, followed as if they were not: in the long run
    as their own chain has it to rounding, and over time to what the solver of
    that follows it to."""
    options = dict(EXACT[kind])
    ranks = [3.0, 1.0, 2.0] if options.pop("ordered", False) else [0.0] * 3

    def built():
        units = [
            spec(E([rate]), E([0.2]), **({"priority": rank} if rank else {}))
            for rate, rank in zip((0.01, 0.02, 0.005), ranks)
        ]
        return beside(units, 2, **options)

    x = np.array([0.0, 1.0, 20.0, 300.0])
    state = {"a": NodeState(alive=False)}
    right = [
        long_run(built()),
        over_time(built(), x),
        over_time(built(), x, state=state),
    ]
    monkeypatch.setattr(_crews, "_wears", lambda rbd, over_time=False: True)
    monkeypatch.setattr(_tied_chain, "wears", lambda rbd, group: True)
    got = [
        long_run(built()),
        over_time(built(), x),
        over_time(built(), x, state=state),
    ]
    np.testing.assert_allclose(got[0], right[0], rtol=1e-9)
    for one, other in zip(got[1:], right[1:]):
        np.testing.assert_allclose(one, other, rtol=1e-4, atol=1e-13)


def test_parts_that_fail_together_queue_in_the_diagram_s_order():
    """Two alike pumps that fail with their supply: the crew mends the supply,
    then the first pump drawn, and then the second. So one is down for longer
    than the other, by a repair for each time that the supply fails (but for
    the few at which one is down already)."""
    pump, failures = spec(W([400.0, 2.0]), LN([2.0, 0.6])), 0.001
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": pump, "b": pump, "supply": spec(E([failures]), LN([1.5, 0.6]))},
        dependencies=[FunctionalDependency("supply", ["a", "b"], "fails")],
        repair_crews=1,
    )
    up = rbd.node_availability()
    repair = np.exp(2.0 + 0.6**2 / 2)
    assert 0.85 < (up["a"] - up["b"]) / (failures * repair) < 1.0


#: What alike parts, that are counted together, have in common.
COUNTED = {
    "one crew": {"repair_crews": 1},
    "shocks": {"ccf_groups": [CCFGroup(["a", "b"], Shocks(1e-3, p=0.5))]},
    "a split rate": {"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(0.1))]},
    "a supply that fails them": {
        "dependencies": [FunctionalDependency("supply", ["a", "b"], "fails")]
    },
}


@pytest.mark.parametrize("kind", COUNTED)
def test_counted_as_told_apart(kind, monkeypatch):
    """Alike parts are counted, and the values are those of a chain that
    tells each from the others."""
    life = E([2e-3]) if kind == "a split rate" else W([500.0, 2.0])

    def built():
        units = dict.fromkeys("ab", spec(life, LN([2.0, 0.6])))
        if kind.startswith("a supply"):
            units["supply"] = spec(E([2e-3]), E([0.3]))
        edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
        return RepairableRBD(edges, units, **COUNTED[kind])

    x = np.array([0.0, 30.0, 300.0])
    got = long_run(built()), over_time(built(), x)
    told_apart(monkeypatch)
    right = long_run(built()), over_time(built(), x)
    for one, other in zip(got, right):
        np.testing.assert_allclose(one, other, rtol=2e-4, atol=1e-13)


# -- against the simulation --------------------------------------------------

SIMULATED = {
    "one crew": {"repair_crews": 1},
    "a shared load": {
        "dependencies": [Cascade("a", ["b"], 3.0), Cascade("b", ["a"], 3.0)]
    },
    "what fails them": {
        "dependencies": [FunctionalDependency("c", ["a", "b"], "fails")]
    },
    "shocks": {"ccf_groups": [CCFGroup(["a", "b"], Shocks(1e-3, p=0.7))]},
}


@pytest.mark.parametrize("kind", SIMULATED)
def test_the_simulation_agrees(kind):
    """Worn parts, over a window from given states: as many failures and as
    long down as plain simulations give, to within their noise."""
    rbd = beside(
        [
            spec(W([150.0, 2.5]), LN([2.5, 0.7])),
            spec(G([3.0, 0.02]), W([15.0, 1.5])),
            spec(W([400.0, 1.3]), LN([1.0, 0.5])),
        ],
        2,
        **SIMULATED[kind],
    )
    state = {"a": NodeState(age=90.0), "b": NodeState(alive=False)}
    last, samples = 300.0, 4000
    ran = rbd.availability(
        last, mc_samples=samples, seed=5, state=state, control_variate=False
    )
    up = ran.mean_availability_interval()
    assert 1 - rbd.mission_unavailability(last, state=state) == pytest.approx(
        up.estimate, abs=4 * up.standard_error
    )
    worked = rbd.expected_events(last, state=state)
    failures = ran.system_failures / samples
    assert worked.system_failures == pytest.approx(
        failures, abs=4 * math.sqrt(1.5 * failures / samples)
    )


# -- what is refused ---------------------------------------------------------


def refused(rbd, match):
    for ask in (rbd.mean_unavailability, lambda: rbd.expected_events(100.0)):
        with pytest.raises(NotImplementedError, match=match) as error:
            ask()
        assert "availability()" in str(error.value)
    assert rbd.analysis_routes()["mean_unavailability"].route == "refused"


def test_what_the_chain_does_not_take():
    wearing, mends = W([500.0, 2.0]), LN([2.0, 0.6])
    dead = W([500.0, 2.0], f0=0.01)
    refused(beside([spec(dead, mends)] * 2, repair_crews=1), "dead on arrival")
    never = surv.LogNormal.from_params([2.0, 0.6], lfp_p=0.9)
    refused(beside([spec(wearing, never)] * 2, repair_crews=1), "never end")
    split = [CCFGroup(["a", "b"], BetaFactor(0.1))]
    refused(
        beside([spec(wearing, mends)] * 2, ccf_groups=split),
        "needs exponential lives",
    )


def test_too_many_states_are_refused_at_once():
    """Five unlike parts that wear, whose load the first takes."""
    units = [
        spec(W([300.0 + 40 * i, 2.0]), LN([2.0, 0.5 + 0.01 * i]))
        for i in range(5)
    ]
    load = Cascade("a", ["b", "c", "d", "e"], 2.0)
    refused(beside(units, 3, dependencies=[load]), "200,000")


def test_a_supply_held_down_keeps_what_needs_it_down():
    """Nothing is then left that moves."""
    unit = spec(W([500.0, 2.0]), LN([2.0, 0.6]))
    rbd = beside(
        [unit] * 3,
        2,
        dependencies=[FunctionalDependency("a", ["b", "c"], "fails")],
        repair_crews=1,
    )
    assert rbd.mean_unavailability(broken_nodes=["a"]) == 1.0
    assert rbd.system_failure_frequency(broken_nodes=["a"]) == 0.0


# -- lives followed up to an age ---------------------------------------------


def test_with_every_part_held_nothing_happens():
    rbd, _ = in_stages("one crew")
    for up, down in (["ab", ""], ["a", "b"], ["", "ab"]):
        held, right = ([*up], [*down]), 0.0 if up else 1.0
        assert rbd.mean_unavailability(*held) == right
        # (Over time a chance of 1 is a sum over the states.)
        for value in (rbd.point_unavailability, rbd.mission_unavailability):
            whole = pytest.approx(right, rel=1e-12, abs=0)
            assert value(50.0, *held) == whole
        assert rbd.expected_events(50.0, *held).system_failures == 0.0


@pytest.mark.parametrize("coupled", ["one crew", "a shared load", "shocks"])
@pytest.mark.parametrize("when", [{}, {"x": 50.0}, {"window": 50.0}])
def test_the_joint_importance_of_two_that_back_each_other_up(coupled, when):
    """It holds them both."""
    rbd, _ = in_stages(coupled)
    joint = rbd.joint_importance(**when)
    assert joint["a", "b"] == pytest.approx(-1.0, rel=1e-9)


def test_slopes_in_what_has_the_wear_followed_by_any_change():
    """Where every repair is at one rate the long run turns on the mean lives
    alone, but with one of the rates moved. In another unit of time the
    availability is the same, and what is paid for failures by that much more
    or less: so what the slopes in the lives' scales come to, each times its
    scale, is what those in the rates do, less the cost."""
    rbd = beside(
        [
            spec(W([scale, 2.0]), E([0.2]), repair_cost=cost)
            for scale, cost in ((100.0, 3.0), (200.0, 5.0), (300.0, 7.0))
        ],
        2,
        repair_crews=1,
    )
    of = ("availability", "cost_rate")
    for quantity, slopes in rbd.parameter_sensitivity(of=of).items():
        scales, rates = (
            math.fsum(
                slopes[lever.key][name] * lever.value
                for lever in rbd.levers()
                if lever.name == name
            )
            for name in ("reliability.alpha", "repairability.failure_rate")
        )
        less = rbd.expected_cost_rate() if quantity == "cost_rate" else 0.0
        assert rates != 0.0
        assert scales == pytest.approx(rates - less, rel=1e-3)


def test_a_slope_that_is_next_to_nothing_says_how_close_it_is():
    """A longer life that is a little longer for its shape and a little
    shorter: the mean of a Weibull's is the least at a shape of 2.17."""
    unit = spec(W([100.0, 2.17]), E([0.2]), repair_cost=3.0)
    rbd = beside([unit, spec(W([100.0, 2.0]), E([0.25]))], repair_crews=1)
    with pytest.warns(UserWarning, match="hardly moves with") as said:
        slopes = rbd.parameter_sensitivity(of=("availability", "cost_rate"))
    assert len(said) == 2
    for warned in said:
        assert "'reliability.beta' of 'a'" in str(warned.message)
        assert "'reliability.alpha' of 'a'" not in str(warned.message)
    down, cost = rbd.mean_unavailability(), rbd.expected_cost_rate()
    for quantity, value in (("availability", down), ("cost_rate", cost)):
        assert abs(slopes[quantity]["a"]["reliability.beta"]) < 1e-2 * value


def test_the_slope_in_the_shape_of_a_life_that_does_not_wear_yet():
    """Over time, of two in parallel and one crew. As the shape of a Weibull
    life leaves 1, its rate of failing at an age goes up by ``fails * (1 +
    log(age / scale))`` times what the shape does, and each failure more that
    this makes moves the chance of both being down later on by what it then
    is from after the failure, less what it is without: an integral over when
    the failure comes and when the unit was put in."""
    fails, mends = 0.01, 0.2
    # Both up; a down; b down; a in repair and b waiting; b and a waiting.
    rates = np.zeros((5, 5))
    for source, target in ((0, 1), (0, 2), (1, 3), (2, 4)):
        rates[source, target] = fails
    for source, target in ((1, 0), (2, 0), (3, 2), (4, 1)):
        rates[source, target] = mends
    rates -= np.diag(rates.sum(axis=1))
    both_down = np.array([0, 0, 0, 1.0, 1.0])
    # While a works, and has not failed: both up, and b down.
    stays = rates[np.ix_([0, 2], [0, 2])]
    nodes, weights = np.polynomial.legendre.leggauss(40)
    nodes, weights = (nodes + 1) / 2, weights / 2

    def more(age):
        return fails * (1 + np.log(age / 100.0))

    def moved(x):
        """How fast the chance at ``x`` goes up, for a's shape."""
        out = 0.0
        for at, weight in zip(x * nodes, x * weights):
            later = expm(rates * (x - at)) @ both_down
            gains = later[[1, 4]] - later[[0, 2]]
            out += weight * more(at) * expm(stays * at)[0] @ gains
            # (Closer to an age of 0, where the log is steep.)
            ages, over = at * nodes**3, 3 * at * nodes**2 * weights
            for age, w in zip(ages, over):
                here = expm(rates * (at - age))[0]
                new = mends * here[[1, 3]]
                out += weight * w * more(age) * new @ expm(stays * age) @ gains
        return out

    x = np.array([5.0, 40.0])
    rbd = beside([spec(W([100.0, 1.0]), E([0.2]))] * 2, repair_crews=1)
    slopes = rbd.parameter_sensitivity(x=x)
    for node in "ab":
        np.testing.assert_allclose(
            slopes[node]["reliability.beta"], [-moved(t) for t in x], rtol=5e-4
        )


@pytest.mark.parametrize(
    "law",
    [W([1.0, 0.6]), W([1.0, 2.0]), W([1.0, 4.5]), LN([0.0, 0.8]), G([7.0, 9])],
)
@pytest.mark.parametrize("last", [0.02, 0.1, 0.3])
def test_what_ends_by_an_age_far_before_the_typical_life(law, last):
    """To a share of the small chance that it has ended by then."""
    tol = 1e-4
    terms = exponentials(time_of(law), tol, 0.01 * last, 8, parts=3, last=last)
    x = last * np.array([0.1, 0.35, 0.5, 0.77, 1.0])
    right = law.ff(x)
    got = -np.expm1(-np.outer(x, terms.rates)) @ terms.shares
    assert np.abs(got - right).max() < 2 * tol * right[-1]


UNLIKE = (
    spec(W([100.0, 1.5]), LN([2.0, 0.5])),
    spec(W([140.0, 2.5]), E([0.1])),
    spec(E([0.008]), W([12.0, 2.0])),
)


def test_each_state_by_itself_agrees_with_what_the_system_turns_on():
    rbd = beside(UNLIKE, needed=2, repair_crews=1)
    states = rbd.crew_states()
    up = np.array([states.node_availability[node] for node in "abc"])
    down = states.probabilities[up.sum(axis=0) < 1.5].sum()
    assert states.probabilities.sum() == pytest.approx(1.0, rel=1e-12)
    assert down == pytest.approx(rbd.mean_unavailability(), rel=WITHIN)


SUPPLY = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "p"), ("b", "p"), ("p", "t")],
    {
        "a": UNLIKE[0],
        "b": UNLIKE[1],
        "p": spec(W([400.0, 2.0]), E([0.2])),
    },
    dependencies=[FunctionalDependency("p", ["a", "b"], "fails")],
)
FEW = {
    "a crew": beside(UNLIKE, repair_crews=1),
    "a supply": SUPPLY,
    "a load": beside(UNLIKE, dependencies=[Cascade("a", ["b", "c"], 2.0)]),
    "shocks": beside(
        UNLIKE, ccf_groups=[CCFGroup(["a", "b", "c"], Shocks(1e-3, 0.5))]
    ),
}


@pytest.mark.parametrize("kind", FEW)
def test_what_takes_too_many_states_is_refused_and_said_beforehand(
    kind, monkeypatch
):
    rbd = FEW[kind]
    routes = rbd.analysis_routes()
    for name in ("mean_unavailability", "point_unavailability"):
        assert routes[name].route == "numerical"
        assert "NotSettled" in routes[name].may_refuse
    # As a few more parts would take them past it.
    monkeypatch.setattr(_worn_chain, "_MOST_FOR_EVER", 50)
    monkeypatch.setattr(_any_lives, "MOST_STATES", 50)
    fresh = RepairableRBD.from_dict(rbd.to_dict())
    with pytest.raises(NotImplementedError, match="(?i)simulat"):
        fresh.mean_unavailability()
    with pytest.raises(NotImplementedError, match="(?i)simulat"):
        fresh.point_unavailability([10.0])


def test_what_stands_beside_a_group_followed_takes_copies():
    """Each of its copies takes off the same share; the group's own are
    refused."""
    unit = spec(E([0.01]), LN([2.0, 0.6]), acquisition_cost=5.0)
    alone = spec(E([0.002]), E([0.1]), acquisition_cost=1.0)
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {"a": unit, "b": dict(unit), "c": alone},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
        downtime_cost_rate=100.0,
    )
    found = rbd.allocate_redundancy(1e5, nodes=["c"], max_units=3)
    # (Given both, whether the pair works does not turn on the copies.)
    pair = 1.0 - rbd.mean_unavailability(working_nodes=["c"])
    down = 1.0 - pair * (1.0 - (0.002 / 0.102) ** found.units["c"])
    assert found.units["c"] > 1
    assert 1.0 - found.availability == pytest.approx(down, rel=1e-9)
    with pytest.raises(NotImplementedError, match="would join the group"):
        rbd.allocate_redundancy(1e5, nodes=["a"], max_units=3)


def test_draws_that_would_follow_the_parts_afresh_are_refused():
    rng = np.random.default_rng(4)
    fitted = surv.Weibull.fit(100.0 * rng.weibull(1.5, 50))
    lone = {"reliability": fitted, "repairability": E([0.1])}
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {"a": UNLIKE[0], "b": {**UNLIKE[1], "reliability": fitted}, "c": lone},
        dependencies=[Cascade("a", ["b"], 2.0)],
    )
    with pytest.raises(NotImplementedError, match="long run"):
        rbd.point_availability_uncertainty([100.0], n_draws=2, seed=1)
