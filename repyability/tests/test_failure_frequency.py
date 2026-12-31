"""How often a system fails at an instant (``failure_frequency``): against
closed forms, chains of states followed exactly, and the expected failures
it is the rate of. The three classes that give it (a repairable diagram, a
fault tree and a network) work it out in one place."""

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from scipy.integrate import quad, solve_ivp

from repyability import (
    BetaFactor,
    CCFGroup,
    FaultTree,
    Network,
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
    Shocks,
)
from repyability.tests.accuracy.by_age import ByAge
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.systems import Stages

E = surv.Exponential.from_params
W = surv.Weibull.from_params
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def one(life, repair, **more):
    """A diagram of one component."""
    spec = {"reliability": life, "repairability": repair, **more}
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


def each_class(life, repair):
    """One repaired part, as a diagram, a fault tree and a network."""
    spec = {"reliability": life, "repairability": repair}
    return (
        one(life, repair),
        FaultTree({"top": ("or", ["a"])}, {"a": spec}),
        Network({"a": ("s", "t", spec)}, "s", "t"),
    )


def staged(stages: int, rate: float, repair: float) -> Chain:
    """A part whose life is ``stages`` exponential stages in turn, each
    left at ``rate``, and whose repair takes an exponential time."""

    def moves(state):
        if state == "down":
            return [(repair, 0, {})]
        after = state + 1 if state + 1 < stages else "down"
        return [(rate, after, {})]

    return Chain({0: 1.0}, moves)


@pytest.mark.parametrize("stages, repair", [(2, 1.0), (3, 100.0), (8, 0.02)])
def test_a_part_that_wears_against_its_stages(stages, repair):
    # A life of stages in turn is a gamma, and its failures come at the
    # last stage's rate: times from a millionth of the mean life on. (The
    # rates below 1e-16 a mean life are lost in the sums' rounding.)
    rate = float(stages)
    life = surv.Gamma.from_params([stages, rate])
    ticks = np.array([1, 3, 20, 400, 5e3, 7e4, 5e5, 1.1e6, 3e6, 5e7])
    right = staged(stages, rate, repair).follow(ticks, 2.0**-20)
    w = right.probability(lambda s: rate * (s == stages - 1))
    for system in each_class(life, E([repair])):
        given = system.failure_frequency(ticks * 2.0**-20)
        np.testing.assert_allclose(given, w, rtol=2e-6, atol=1e-16)


@pytest.mark.parametrize(
    "life", [W([1.0, 0.7]), E([1.0]), W([1.0, 1.5]), W([1.0, 3.0])]
)
def test_it_starts_at_the_first_units_density(life):
    # Until a repair can have ended, a part's failures are those of the
    # unit it started with: its life's density, however early.
    x = np.array([1e-9, 1e-6, 1e-4, 1e-2, 0.5, 0.99])
    for system in each_class(life, surv.ExactEventTime.from_params(1.0)):
        given = system.failure_frequency(x)
        np.testing.assert_allclose(given, life.df(x), rtol=1e-10)


def test_two_alike_in_parallel():
    # The pair fails when one does with the other down: 2 q(t) λ (1 - q(t)).
    lam, mu = 1e-3, 0.1
    spec = {"reliability": E([lam]), "repairability": E([mu])}
    pair = RepairableRBD(PARALLEL, {"a": spec, "b": spec})
    x = np.array([[0.0, 1e-9, 1e-3], [1.0, 40.0, 1e5]])
    q = -lam / (lam + mu) * np.expm1(-(lam + mu) * x)
    given = pair.failure_frequency(x)
    np.testing.assert_allclose(given, 2 * q * lam * (1 - q), rtol=1e-12)
    assert given.shape == (2, 3)
    at = pair.failure_frequency(40.0)
    assert isinstance(at, float) and at == given[1, 1]
    assert pair.failure_frequency(1e9) == pytest.approx(
        pair.system_failure_frequency(), rel=1e-12
    )
    # A node held working never fails, and holds the pair up; one held
    # failed leaves the other alone.
    assert pair.failure_frequency(40.0, working_nodes=["a"]) == 0.0
    alone = pair.failure_frequency(40.0, broken_nodes=["a"])
    assert alone == pytest.approx(lam * (1 - q[1, 1]), rel=1e-12)


def test_from_a_state():
    # A unit 700 h old fails at its density given that it has lived so
    # long, and one under repair cannot fail before it is back.
    life, repair = W([1000.0, 3.0]), surv.ExactEventTime.from_params(50.0)
    part = one(life, repair)
    x = np.array([0.0, 1e-3, 10.0, 49.0])
    aged = part.failure_frequency(x, state={"a": NodeState(age=700.0)})
    right = life.df(700.0 + x) / life.sf(700.0)
    np.testing.assert_allclose(aged, right, rtol=1e-10)
    down = NodeState(alive=False, down_for=20.0)
    back = part.failure_frequency([0.0, 29.0, 31.0, 60.0], state={"a": down})
    # It is back 30 h on, new.
    right = [0.0, 0.0, life.df(1.0), life.df(30.0)]
    np.testing.assert_allclose(back, right, rtol=1e-9, atol=1e-18)


def test_called_on_at_0_it_may_not_start():
    # One in ten does not start, and is repaired in 50 h exactly: the rest
    # fail at the life's density, and a new unit is in from then on, for
    # each that did not start or has failed since.
    life, repair = W([1000.0, 3.0]), surv.ExactEventTime.from_params(50.0)
    called = {"a": NodeState(start_probability=0.9)}
    part = one(life, repair)
    given = part.failure_frequency([1.0, 49.0, 60.0], state=called)
    points, weights = np.polynomial.legendre.leggauss(8)
    failed_at = 5.0 * (points + 1.0)
    twice = 5.0 * np.sum(
        weights * life.df(failed_at) * life.df(10 - failed_at)
    )
    third = 0.9 * (life.df(60.0) + twice) + 0.1 * life.df(10.0)
    right = [0.9 * life.df(1.0), 0.9 * life.df(49.0), third]
    np.testing.assert_allclose(given, right, rtol=1e-6)


def test_units_put_in_at_exact_times():
    # Replaced at each 100 h of age in no time, and a repair longer than
    # all of it: at each time the unit is the first's replacement, if none
    # has failed, as many hours old as since the last.
    life, repair = W([1000.0, 3.0]), surv.ExactEventTime.from_params(1000.0)
    since = np.array([1e-3, 1.0, 50.0, 99.999])
    x = 100.0 * np.arange(5)[:, None] + since
    alive = life.sf(100.0) ** np.arange(5)[:, None]
    part = one(life, repair, preventive={"interval": 100.0})
    np.testing.assert_allclose(
        part.failure_frequency(x), alive * life.df(since), rtol=1e-9
    )
    # The replacement takes 2 h exactly, and the next is as old as since.
    slow = one(
        life,
        repair,
        preventive={
            "interval": 100.0,
            "duration": surv.ExactEventTime.from_params(2.0),
        },
    )
    x = 102.0 * np.arange(5)[:, None] + since
    np.testing.assert_allclose(
        slow.failure_frequency(x),
        alive * life.df(since),
        rtol=1e-9,
        atol=1e-20,
    )
    assert slow.failure_frequency(101.0) == pytest.approx(0.0, abs=1e-18)
    # A better life from 250 h on: the units put in from then have it.
    better = W([3000.0, 2.0])
    upgraded = one(
        life,
        repair,
        preventive={"interval": 100.0},
        upgrade={
            "at": 250.0,
            "reliability": better,
            "replace_in_service": False,
        },
    )
    x = 100.0 * np.arange(5)[:, None] + since
    right = alive * life.df(since)
    first = life.sf(100.0) ** 3
    right[3] = first * better.df(since)
    right[4] = first * better.sf(100.0) * better.df(since)
    np.testing.assert_allclose(upgraded.failure_frequency(x), right, rtol=1e-9)


@pytest.mark.parametrize("shape", [1.5, 3.0, 5.0])
@pytest.mark.parametrize("age", [0.02, 0.5])
def test_the_rate_s_jump_at_a_replacement(shape, age):
    # Repaired in no time, others have failed and been replaced meanwhile:
    # they go on ageing at the replacement of the one put in at 0 that has
    # not, and the rate changes by that one's alone, from f(T) to S(T) f(0).
    life = W([1.0, shape])
    part = one(life, "instant", preventive={"interval": age})
    n = np.arange(1, 6)
    near = 1e-9 * age
    before, after = part.failure_frequency([n * age - near, n * age + near])
    jump = life.df(age) - life.sf(age) * life.df(near)
    jump = life.sf(age) ** (n - 1) * jump
    np.testing.assert_allclose(before, after + jump, rtol=5e-5)


@pytest.mark.parametrize("dead", [0.1, 0.5])
def test_dead_on_arrival_after_a_repair_of_a_fixed_time(dead):
    # Each repair, a second exactly, may put in a unit dead on arrival. At
    # times far short of the life, with ``N`` of them before the failure at
    # ``x``, wherever they come: ``(N + 1) a^N f(x - N)``.
    life, base = W([1e6, 1.5], f0=dead), W([1e6, 1.5])
    part = one(life, surv.ExactEventTime.from_params(1.0))
    x = np.array([0.5, 1.0001, 1.01, 1.4, 3.001, 3.7, 12.2])
    n = np.arange(60)[:, None]
    ages = np.maximum(x - n, 0.0)
    right = np.sum((n + 1) * dead**n * (1 - dead) * base.df(ages), axis=0)
    np.testing.assert_allclose(part.failure_frequency(x), right, rtol=1e-6)


def test_dead_on_arrival_after_a_repair_of_any_length():
    # A constant rate while up, and at each repair's end a unit dead with
    # its chance: λ A + μ d D, D = 1 - A, with A' = μ (1 - d) D - λ A.
    lam, mu, dead = 0.01, 0.5, 0.3
    settles = lam + mu * (1 - dead)
    up = mu * (1 - dead) / settles
    x = np.array([0.0, 1e-6, 1e-3, 1.0, 5.0, 400.0])
    a = up + (1 - dead - up) * np.exp(-settles * x)
    right = lam * a + mu * dead * (1 - a)
    for system in each_class(E([lam], f0=dead), E([mu])):
        np.testing.assert_allclose(
            system.failure_frequency(x), right, rtol=1e-6
        )


def test_dead_on_arrival_and_replaced_at_once():
    # Units are put in until one works, d / (1 - d) dead ones on average:
    # after each failure of one that works, w of them per unit of time, and
    # after each replacement at 100 h of one put in after a failure. (One
    # never failed is replaced at an exact time, which is no rate.)
    life, dead = W([300.0, 3.0]), 0.2
    kept = {"preventive": {"interval": 100.0}}
    given = one(W([300.0, 3.0], f0=dead), "instant", **kept)
    alive = one(life, "instant", **kept)
    x = np.array([1.0, 60.0, 99.0, 101.0, 350.0, 2005.0])
    replaced = np.zeros(len(x))
    for k in range(1, 21):
        since = x - 100.0 * k
        w = alive.failure_frequency(np.maximum(since, 0.0))
        replaced += life.sf(100.0) ** k * np.where(since > 0.0, w, 0.0)
    right = (alive.failure_frequency(x) + dead * replaced) / (1 - dead)
    np.testing.assert_allclose(given.failure_frequency(x), right, rtol=2e-5)


def test_a_life_that_starts_after_a_while():
    # None can fail in the first 50 h; from then, the first unit's density.
    life = W([1000.0, 1.5], gamma=50.0)
    x = np.array([10.0, 50.0, 50.0 + 1e-6, 50.5, 90.0, 400.0])
    right = np.append([0.0, 0.0], life.df(x[2:]))
    for system in each_class(life, surv.ExactEventTime.from_params(500.0)):
        given = system.failure_frequency(x)
        np.testing.assert_allclose(given, right, rtol=1e-9)


def test_failures_at_exact_times_have_no_rate():
    # A fifth of the units are dead on arrival: the first fails at 0 with
    # that chance, which is no rate, and what is left of it at its density
    # (a life's ``df`` gives the fifth itself at 0). Each repaired in an
    # hour exactly, none is back before then.
    life = W([1000.0, 2.0], f0=0.2)
    hour = surv.ExactEventTime.from_params(1.0)
    x = np.array([0.0, 1e-6, 0.5, 0.9])
    right = 0.8 * W([1000.0, 2.0]).df(x)
    for system in each_class(life, hour):
        given = system.failure_frequency(x)
        np.testing.assert_allclose(given, right, rtol=1e-9, atol=1e-18)
        assert system.expected_failures(0.5) == pytest.approx(
            float(life.ff(0.5)), rel=1e-9
        )
    # A life known exactly has no density at all.
    ends = one(surv.ExactEventTime.from_params(100.0), hour)
    np.testing.assert_array_equal(ends.failure_frequency([50.0, 99.0]), 0.0)
    assert ends.expected_failures(100.5) == pytest.approx(1.0)
    # One that is over by 100 h, or before at another part's density.
    wear = W([200.0, 2.0])
    ends = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": wear, "b": surv.ExactEventTime.from_params(100.0)},
    )
    part = one(ends, surv.ExactEventTime.from_params(1000.0))
    x = np.array([50.0, 100.0 - 1e-6, 100.0, 100.0 + 1e-6, 150.0])
    right = np.append(wear.df(x[:2]), [0.0, 0.0, 0.0])
    given = part.failure_frequency(x)
    np.testing.assert_allclose(given, right, rtol=1e-5, atol=1e-12)


def test_a_part_not_repaired_that_ends_at_an_exact_time():
    # A seal that lasts 100 h, and a wire that wears, neither ever replaced,
    # beside a pump that is repaired: the seal's end has no rate, and
    # nothing can fail the system once it is down for good.
    line = NonRepairableRBD(
        SERIES, {"a": surv.ExactEventTime.from_params(100.0), "b": E([0.02])}
    )
    pump = {"reliability": E([0.01]), "repairability": E([1.0])}
    x = np.array([0.0, 50.0, 100 - 1e-9, 100.0, 100 + 1e-9, 150.0])
    up = np.where(x < 100, np.exp(-0.02 * x), 0.0)
    right = 0.03 * up * (1 + 0.01 * np.exp(-1.01 * x)) / 1.01
    for system in (
        FaultTree({"top": ("or", ["p", "w"])}, {"p": pump, "w": line}),
        Network({"p": ("s", "m", pump), "w": ("m", "t", line)}, "s", "t"),
    ):
        given = system.failure_frequency(x)
        np.testing.assert_allclose(given, right, rtol=1e-6, atol=1e-12)


def test_with_one_repair_crew():
    # Two parts and one crew: (parts down, or a part's name down and which
    # waits).
    rates, repairs = {"a": 0.02, "b": 0.005}, {"a": 0.5, "b": 0.1}

    def moves(state):
        # The jobs, the one in hand first.
        for part in "ab":
            if part not in state:
                yield rates[part], state + (part,), {}
        if state:
            yield repairs[state[0]], state[1:], {}

    specs = {
        p: {"reliability": E([rates[p]]), "repairability": E([repairs[p]])}
        for p in "ab"
    }
    hours = np.array([1, 5, 40, 300])
    followed = Chain({(): 1.0}, moves).follow(hours)

    def failing(state):  # what takes the pair in parallel down
        up = [p for p in "ab" if p not in state]
        return rates[up[0]] if len(up) == 1 else 0.0

    pair = RepairableRBD(PARALLEL, specs, repair_crews=1)
    np.testing.assert_allclose(
        pair.failure_frequency(hours), followed.probability(failing), rtol=1e-9
    )
    line = RepairableRBD(SERIES, specs, repair_crews=1)
    np.testing.assert_allclose(
        line.failure_frequency(hours),
        followed.probability(lambda s: sum(rates.values()) * (not s)),
        rtol=1e-9,
    )


def test_with_a_common_cause():
    # A tenth of the failures fail both: each part alone at 0.9 of its
    # rate, and both at once at 0.1 of it, whichever are up.
    lam, mu, beta = 0.01, 0.2, 0.1

    def moves(down):
        for part in "ab":
            if part not in down:
                yield (1 - beta) * lam, down | {part}, {}
            else:
                yield mu, down - {part}, {}
        if len(down) < 2:
            yield beta * lam, frozenset("ab"), {}

    def failing(down):
        alone = (1 - beta) * lam if len(down) == 1 else 0.0
        return alone + (beta * lam if len(down) < 2 else 0.0)

    hours = np.array([1, 5, 40, 300])
    followed = Chain({frozenset(): 1.0}, moves).follow(hours)
    spec = {"reliability": E([lam]), "repairability": E([mu])}
    group = CCFGroup(["a", "b"], BetaFactor(beta))
    right = followed.probability(failing)
    for system in (
        RepairableRBD(PARALLEL, {"a": spec, "b": spec}, ccf_groups=[group]),
        FaultTree(
            {"top": ("and", ["a", "b"])},
            {"a": spec, "b": spec},
            ccf_groups=[group],
        ),
    ):
        np.testing.assert_allclose(
            system.failure_frequency(hours), right, rtol=1e-9
        )


@pytest.mark.parametrize("crews", [None, 1])
@pytest.mark.parametrize("down", [(), ("a",)], ids=["new", "a down"])
def test_with_shocks(crews, down):
    # Each part fails at its own rate, and shocks from outside fail each of
    # those up with a chance of 0.7: the parts down, in the order they fail
    # in (a first, of two struck at once), which one crew mends them in.
    rates, mend, shock, p = {"a": 0.004, "b": 0.001}, 0.05, 0.002, 0.7

    def moves(jobs):
        fails = [((part,), rates[part] + shock * p * (1 - p)) for part in "ab"]
        for struck, rate in fails + [(("a", "b"), shock * p**2)]:
            struck = tuple(part for part in struck if part not in jobs)
            if struck:
                yield rate, jobs + struck, {}
        for job in jobs[:crews]:
            yield mend, tuple(part for part in jobs if part != job), {}

    def failing(jobs):
        return sum(
            r for r, after, _ in moves(jobs) if len(after) == 2 > len(jobs)
        )

    steps = np.array([1, 100, 4000, 30_000, 500_000])
    hours = steps / 128
    followed = Chain({down: 1.0}, moves).follow(steps, step=1 / 128)
    pair = RepairableRBD(
        PARALLEL,
        {
            part: {"reliability": E([rate]), "repairability": E([mend])}
            for part, rate in rates.items()
        },
        ccf_groups=[CCFGroup(["a", "b"], Shocks(shock, p))],
        repair_crews=crews,
    )
    state = {part: NodeState(alive=False) for part in down}
    right = followed.probability(failing)
    np.testing.assert_allclose(
        pair.failure_frequency(hours, state=state), right, rtol=1e-9
    )
    np.testing.assert_allclose(
        pair.vesely_rate(hours, state=state),
        right / followed.probability(lambda jobs: len(jobs) < 2),
        rtol=1e-9,
    )


@pytest.mark.parametrize("crews", [None, 1])
def test_a_repair_that_takes_no_time(crews):
    # "a" is mended as it fails, so side by side with "b" the system fails
    # only at a failure of "a" while "b" is down: for that instant alone,
    # or with one crew, which is then at "b", until it is back.
    a, b, mend = 0.004, 0.001, 0.05

    def moves(jobs):
        if "b" not in jobs:
            yield b, ("b",), {}
        else:
            yield mend, (), {}
            if crews and "a" not in jobs:
                yield a, ("b", "a"), {}

    steps = np.array([1, 100, 4000, 30_000, 500_000])
    hours = steps / 128
    followed = Chain({(): 1.0}, moves).follow(steps, step=1 / 128)
    pair = RepairableRBD(
        PARALLEL,
        {
            "a": {"reliability": E([a]), "repairability": "instant"},
            "b": {"reliability": E([b]), "repairability": E([mend])},
        },
        repair_crews=crews,
    )
    right = followed.probability(lambda jobs: a * (jobs == ("b",)))
    np.testing.assert_allclose(pair.failure_frequency(hours), right, rtol=1e-9)
    np.testing.assert_allclose(
        pair.vesely_rate(hours),
        right / followed.probability(lambda jobs: "a" not in jobs),
        rtol=1e-9,
    )


def test_a_nested_diagram_is_its_parts_drawn_out():
    wear = {"reliability": W([100.0, 2.0]), "repairability": E([0.1])}
    pair = RepairableRBD(PARALLEL, {"a": wear, "b": wear})
    outer = RepairableRBD(
        [("s", "pair"), ("pair", "c"), ("c", "t")], {"pair": pair, "c": wear}
    )
    flat = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {"a": wear, "b": wear, "c": wear},
    )
    x = [0.0, 1e-6, 3.0, 80.0, 500.0]
    np.testing.assert_allclose(
        outer.failure_frequency(x), flat.failure_frequency(x), rtol=1e-12
    )


def test_a_hidden_failure():
    # Tested every 100 h and repaired in no time: new again at each test,
    # it fails at its density since the last (a wearing life, kept from
    # test to test, at its hazard over what is left up).
    rate = 1e-3
    tested = one(E([rate]), "instant", inspection={"interval": 100.0})
    x = np.array([0.0, 60.0, 100.0, 160.0, 499.0])
    np.testing.assert_allclose(
        tested.failure_frequency(x),
        rate * np.exp(-rate * (x % 100)),
        rtol=1e-12,
    )
    life = W([1000.0, 2.0])
    worn = one(life, "instant", inspection={"interval": 100.0})
    first = np.array([0.0, 30.0, 99.0])
    np.testing.assert_allclose(
        worn.failure_frequency(first), life.df(first), rtol=1e-9
    )
    # In the second interval: the first unit, found working at 100 h, or
    # the new one that replaced it.
    second = np.array([100.0, 130.0, 199.0])
    np.testing.assert_allclose(
        worn.failure_frequency(second),
        life.df(second) + life.ff(100.0) * life.df(second - 100.0),
        rtol=1e-9,
    )


def test_tests_that_find_some_failures():
    # A failure is found by the next test, each 100 h, with a chance of 0.6,
    # and else by the next full one, each 500 h: up just after a test are
    # those up just before it and 0.6 of those that failed since the last.
    rate = 1e-3
    tests = {"interval": 100.0, "coverage": 0.6, "full_test": 500.0}
    part = one(E([rate]), "instant", inspection=tests)
    x = np.array([0.0, 60.0, 130.0, 480.0, 510.0, 5490.0])
    lasts = np.exp(-rate * 100.0)
    since_full = x % 500.0 // 100.0
    up = (lasts + 0.6 * (1.0 - lasts)) ** since_full
    up = up * np.exp(-rate * (x % 100.0))
    np.testing.assert_allclose(
        part.failure_frequency(x), rate * up, rtol=1e-12
    )


def test_a_tested_unit_upgraded():
    # Tested each 100 h, and from 250 h on units of another rate are put in:
    # at once, or once a test finds the one in service failed. Each unit in
    # fails at its own rate until it does.
    old, new, tests = 1e-3, 4e-4, {"interval": 100.0}

    def rate(kept, x):
        upgrade = {"at": 250.0, "reliability": E([new])}
        if kept:
            upgrade["replace_in_service"] = False
        part = one(E([old]), "instant", inspection=tests, upgrade=upgrade)
        return part.failure_frequency(x)

    x = np.array([30.0, 240.0, 270.0, 330.0, 480.0, 1250.0])
    since = np.where(x < 250.0, x % 100.0, np.minimum(x % 100.0, x - 250.0))
    of = np.where(x < 250.0, old, new)
    np.testing.assert_allclose(
        rate(False, x), of * np.exp(-of * since), rtol=1e-9
    )
    # Kept, it is found failed at the tests from 300 h on.
    since = x % 100.0
    still = np.exp(-old * 100.0 * np.maximum(x // 100.0 - 2.0, 0.0))
    right = still * old * np.exp(-old * since)
    right += (1.0 - still) * new * np.exp(-new * since)
    np.testing.assert_allclose(rate(True, x), right, rtol=1e-6)


def test_from_a_state_down():
    # Down at 0, in a repair of no fixed length: no unit is put in at an
    # exact time, and the rate is that of what expected_failures counts.
    part = one(W([1000.0, 2.0]), surv.LogNormal.from_params([2.0, 0.5]))
    state = {"a": NodeState(alive=False, down_for=3.0)}
    x = np.array([5.0, 40.0, 300.0, 900.0])
    counts = part.expected_failures(
        np.concatenate([x - 0.05, x + 0.05]), state=state
    )
    np.testing.assert_allclose(
        part.failure_frequency(x, state=state),
        (counts[4:] - counts[:4]) / 0.1,
        rtol=1e-4,
    )


#: Diagrams of every way the rate is worked out: grids, closed forms,
#: chains, tests, a duty, an upgrade, one diagram in another.
KINDS = [
    "koon",
    "nested_one_level",
    "inspected",
    "age replacement, priced",
    "upgraded at a time, age-replaced",
    "upgraded at a time, the unit in service kept",
    "minimal repair in no time",
    "tested, Weibull",
    "tested, taking time",
    "tested, missing",
    "operated part of the time, tested by running hours",
    "on a duty plan that changes, renewed in no time",
    "nonrepairable_objects",
    "upgraded at a time, tested, the unit in service kept",
    "degrading capacity",
    "Markov component beside one repair crew",
    "standby group",
    "load-sharing group",
    "common cause, tested",
    "common cause, timed tests and repairs",
    "shocks, exponential, tested",
    "a call-out crew",
]


@pytest.fixture(scope="module")
def kinds():
    from repyability.tests import catalogue

    return catalogue.repairable_kinds()


@pytest.mark.parametrize("name", KINDS)
def test_it_is_the_rate_of_what_expected_failures_counts(kinds, name):
    # Its integral over a window in which nothing happens at an exact time
    # is the expected failures' increase (their own error is some 1e-7).
    rbd = kinds[name]
    points, weights = np.polynomial.legendre.leggauss(8)
    edges = np.linspace(111.0, 119.0, 9)
    half = np.diff(edges)[:, None] / 2
    x = edges[:-1, None] + half * (points + 1)
    total = np.sum(half * weights * rbd.failure_frequency(x))
    before, after = rbd.expected_failures([111.0, 119.0])
    np.testing.assert_allclose(total, after - before, rtol=1e-6)


@pytest.mark.parametrize("c", [1e-6, 1 / 8760, 1e6])
def test_it_scales_with_the_unit_of_time(c):
    x = np.array([0.0, 1e-3, 50.0, 200.0, 201.0, 5000.0])

    def plant(c):
        kept = {
            "interval": 200.0 * c,
            "duration": surv.ExactEventTime.from_params(2.0 * c),
        }
        return RepairableRBD(
            SERIES,
            {
                "a": {
                    "reliability": W([1000.0 * c, 2.5]),
                    "repairability": surv.LogNormal.from_params(
                        [2.0 + np.log(c), 0.5]
                    ),
                    "preventive": kept,
                },
                "b": {
                    "reliability": W([500.0 * c, 0.8]),
                    "repairability": E([0.1 / c]),
                },
            },
        )

    np.testing.assert_allclose(
        plant(c).failure_frequency(x[1:] * c) * c,
        plant(1.0).failure_frequency(x[1:]),
        rtol=1e-7,
    )
    # (A life of shape under 1 starts at an infinite rate.)
    assert plant(c).failure_frequency(0.0) == np.inf


@pytest.mark.parametrize(
    "more, why",
    [
        (
            {"preventive": {"policy": "block", "interval": 100.0}},
            "replaced, or inspected, on a calendar",
        ),
        (
            {"repair": {"model": "kijima1", "q": 1.0}},
            "repaired but not renewed, in repairs that take time",
        ),
    ],
)
def test_what_has_no_rate_is_refused(more, why):
    spec = {"reliability": W([1000.0, 2.0]), "repairability": E([0.1])}
    part = RepairableRBD([("s", "a"), ("a", "t")], {"a": {**spec, **more}})
    with pytest.raises(NotImplementedError, match=why) as error:
        part.failure_frequency(50.0)
    assert "Component 'a'" in str(error.value)
    assert "expected_failures" in str(error.value)
    # The way round, and a part held is not asked.
    assert part.expected_failures(50.0) > 0.0
    assert part.failure_frequency(50.0, working_nodes=["a"]) == 0.0


# -- at an instant where a rate is infinite -----------------------------------


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("start", [0.0, 30.0])
@pytest.mark.parametrize(
    "shapes, limit",
    [
        # Side by side, each failed by a time ``x`` since the start with
        # chance ``(x / 100) ** b``: all of them with ``(x / 100) ** (the
        # sum of the shapes)``, whose rate starts at the sum over 100 where
        # that is 1, and at 0 or without limit on either side of it.
        ((0.5, 0.5), 0.01),
        ((1 / 3, 1 / 3, 1 / 3), 0.01),
        ((0.25, 0.25, 0.25, 0.25), 0.01),
        ((0.2, 0.8), 0.01),
        ((0.501, 0.5), 0.0),
        ((0.6, 0.9), 0.0),
        ((0.5, 1.0), 0.0),
        ((0.499, 0.5), np.inf),
        ((0.3, 0.3), np.inf),
    ],
)
def test_the_rate_just_after_lives_start_at_infinite_rates(
    shapes, limit, start, scale
):
    from repyability import Network

    specs = {
        f"n{i}": {
            "reliability": W([100.0 * scale, b], gamma=start * scale),
            "repairability": E([0.5 / scale]),
        }
        for i, b in enumerate(shapes)
    }
    rbd = RepairableRBD(
        [("s", n) for n in specs] + [(n, "t") for n in specs], specs
    )
    # The last not repaired, which changes nothing at the start.
    models = {**specs, n_last(specs): specs[n_last(specs)]["reliability"]}
    net = Network({n: ("a", "b", m) for n, m in models.items()}, "a", "b")
    for system in (rbd, net):
        found = system.failure_frequency(start * scale) * scale
        if start == 0.0:
            assert found == pytest.approx(limit, rel=1e-8, abs=1e-12)
        elif 0.0 < abs(1.0 - sum(shapes)) < 0.01 or (
            limit == 0.01 and min(shapes) < 0.5
        ):
            # Next to 30, a float is too far on to tell every power of the
            # time since from a constant: told right, or not told.
            assert np.isnan(found) or found == pytest.approx(limit, rel=1e-3)
        else:
            assert found == pytest.approx(limit, rel=1e-3, abs=1e-12)


def n_last(names):
    return list(names)[-1]


def test_a_limit_that_cannot_be_told_is_not_a_number(monkeypatch):
    from repyability.rbd import _windows

    curve = type(
        "Curve", (), {"intensity": lambda self, x: np.full(x.shape, np.inf)}
    )()
    monkeypatch.setattr(
        _windows,
        "_critical_at",
        lambda rbd, curves, x, *held: (None, {"a": 0.0 * x}, None, None, {}),
    )
    found = _windows._failing(None, {"a": curve}, np.array([0.0, 5.0]))
    assert np.isnan(found).all()


@pytest.mark.parametrize("task", [None, 80.0])
@pytest.mark.parametrize(
    "dead, shape, rate", [(0.35, 1 / 9, 0.0046), (0.3, 0.5, 0.05)]
)
def test_dead_on_arrival_again_and_again(dead, shape, rate, task):
    """Some units dead on arrival, and no live one that fails within 93 h: the
    failures before that are of dead ones, each at the end of so many gamma
    repairs one after another, which are gamma together."""
    unit = {
        "reliability": surv.Gamma.from_params(
            [0.437, 3.78e-4], gamma=93.3, f0=dead
        ),
        "repairability": surv.Gamma.from_params([shape, rate]),
    }
    if task is not None:
        unit["preventive"] = {"interval": task, "duration": "instant"}
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    times = np.array([0.01, 0.5, 1.6, 12.0, 40.0, 79.0])
    right = sum(
        dead ** (n + 1) * stats.gamma.pdf(times, n * shape, scale=1 / rate)
        for n in range(1, 80)
    )
    given = rbd.failure_frequency(times)
    np.testing.assert_allclose(given, right, rtol=1e-6)
    later = rbd.failure_frequency(np.append(times, 2830.0))[:-1]
    np.testing.assert_allclose(later, right, rtol=1e-6)


@pytest.mark.parametrize("takes", [None, 10.0], ids=["no time", "10 h"])
def test_dead_on_arrival_and_replaced_at_an_age_with_quick_repairs(takes):
    # Up at a constant rate of failure, in repair, or replaced at 500 h (for
    # an exponential time, or at once): each unit put in is dead with its
    # chance. Until 1000 h, those replaced were put in by ``x - 500``.
    lam, mu, dead, age = 0.001, 1.0, 0.1, 500.0
    settles = lam + mu * (1 - dead)
    long_up = mu * (1 - dead) / settles

    def down(x):
        return 1 - long_up - (1 - dead - long_up) * np.exp(-settles * x)

    left = np.exp(-lam * age)
    planned = {"interval": age}
    if takes is not None:
        planned["duration"] = E([1 / takes])
    unit = one(E([lam], f0=dead), E([mu]), preventive=planned)

    x = [0.0, 0.001, 0.01, 0.5, 3.0, 40.0, 499.0, 499.3, 499.97, 500 - 1e-6]
    x = np.array(x)
    right = lam * (1 - down(x)) + mu * dead * down(x)
    later = np.array([500.001, 500.5, 505.0, 560.0, 999.0])
    given = unit.failure_frequency(np.append(x, later))
    np.testing.assert_allclose(given[: len(x)], right, rtol=1e-6)

    # Beyond it, the chances of being up, in repair and being replaced.
    def replaced(t):
        return mu * (1 - dead) * down(t - age) * left

    def moves(t, chances):
        up, mended, planned = chances
        falls = lam * up + dead * mu * mended
        put_in, due = mu * mended, replaced(t)
        if takes is None:
            at_work, back = 0.0, due
        else:
            at_work, back = due - planned / takes, planned / takes
        return [
            (1 - dead) * (put_in + back) - lam * up - due,
            falls + dead * back - put_in,
            at_work,
        ]

    first = (1 - dead) * left
    at_age = [1 - down(age) - first, down(age), first]
    if takes is None:
        at_age = [1 - down(age) - dead * first, down(age) + dead * first, 0]
    followed = solve_ivp(
        moves,
        (age, later[-1]),
        at_age,
        "LSODA",
        later,
        rtol=1e-11,
        atol=1e-14,
    ).y
    back = replaced(later) if takes is None else followed[2] / takes
    right = lam * followed[0] + dead * (mu * followed[1] + back)
    np.testing.assert_allclose(given[len(x) :], right, rtol=1e-5)


@pytest.mark.parametrize(
    "repair", [E([0.25]), surv.LogNormal.from_params([1.0, 0.8])]
)
@pytest.mark.parametrize(
    "takes",
    [E([0.5]), E([0.5], gamma=2.0), surv.Gamma.from_params([3.0, 1.5])],
    ids=["2 h or so", "2 h at least", "in stages"],
)
@pytest.mark.parametrize("since", [None, 13.8], ids=["new", "down"])
def test_at_a_constant_rate_while_up_about_a_replacement(takes, repair, since):
    """Minutes, or hours, after a unit is replaced at its age, in a time that
    varies, it is up again or not: it fails at its rate while it is."""
    lam, age = 1 / 400, 100.0
    unit = one(
        E([lam]), repair, preventive={"interval": age, "duration": takes}
    )
    state = None
    if since is not None:
        state = {"a": NodeState(alive=False, down_for=since)}
    after = np.array([-20.0, -0.01, 0.01, 0.1, 0.7, 2.0, 2.05, 3.0, 9.0, 40.0])
    times = np.add.outer(age * np.array([1.0, 2.0, 5.0]), after).ravel()
    often = unit.failure_frequency(times, state=state)
    up = unit.point_availability(times, state=state)
    np.testing.assert_allclose(often, lam * up, rtol=1e-4)


def stages(k: int, mean: float, dead: float = 0.0) -> Stages:
    """A time of ``k`` stages, or none with the chance ``dead``."""
    return Stages(((1.0, k, k / mean),), dead)


def against_its_equations(unit: ByAge, times):
    state = {"a": unit.state} if unit.state else None
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit.spec()})
    often = rbd.failure_frequency(times, state=state)
    np.testing.assert_allclose(often, unit.rates(times)[2], rtol=1e-4)


@pytest.mark.parametrize("down", [None, ("repair", 1.0)], ids=["new", "down"])
def test_minutes_before_the_first_of_those_dead_on_arrival_is_replaced(down):
    """A unit that is now and then dead on arrival, and wears: right up to
    the first replacement, before which it fails ever more often."""
    unit = ByAge(stages(3, 1000.0, 0.14), stages(2, 2.0), 555.0, down=down)
    before = np.array([60.0, 15.0, 5.0, 0.75, 0.05]) / 60
    against_its_equations(unit, 555.0 - before)


@pytest.mark.parametrize("takes", [0.05, 0.2])
def test_the_minutes_that_a_replacement_takes(takes):
    """New units, which fail more often than the old ones here, come in as
    the replacements are over: at the very age, and minutes after it."""
    life = Stages(((0.75, 1, 1 / 700.0), (0.25, 1, 1 / 1800.0)))
    unit = ByAge(life, stages(1, 140.0), 632.0, stages(1, takes))
    after = np.array([0.0, 0.01, 0.05, 0.1, 0.5, 2.0])
    against_its_equations(unit, np.r_[632.0 + after, 1264.0 + after])


@pytest.mark.parametrize("least", [0.0, 0.3, 24.0])
@pytest.mark.parametrize("shape", [0.5, 1.0, 2.0])
def test_new_units_that_fail_early_after_a_test(shape, least):
    """A test finds the failed ones, whose repairs take at least so long, and
    many of the units put in then fail early: from the instant that the first
    of them can be back, how fast they go in against how fast they fail."""
    life, takes = (
        stats.weibull_min(0.7, scale=1000.0),
        stats.weibull_min(shape, scale=0.5),
    )
    repair = W([0.5, shape], gamma=least) if least else W([0.5, shape])
    tested = one(W([1000.0, 0.7]), repair, inspection={"interval": 1000.0})

    def failing(since: float) -> float:
        """Of the units put in ``since`` the first of them could be."""

        def from_an_end(one, other):
            # (By the fourth root of the time from where it has no bound.)
            def there(z):
                return one(z**4) * other(since - z**4) * 4.0 * z**3

            return quad(there, 0.0, (since / 2.0) ** 0.25, epsrel=1e-11)[0]

        put_in = from_an_end(takes.pdf, life.pdf)
        return life.cdf(1000.0) * (put_in + from_an_end(life.pdf, takes.pdf))

    since = np.array([0.0, 1e-6, 1e-3, 0.01, 0.03, 0.1, 1.0])
    times = 1000.0 + least + since
    right = [
        life.pdf(t) + (failing(t - 1000.0 - least) if after else 0.0)
        for t, after in zip(times, since)
    ]
    np.testing.assert_allclose(tested.failure_frequency(times), right, 2e-5)
