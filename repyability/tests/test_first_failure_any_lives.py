"""The first system failure of redundant units whose lives and repairs are
followed over time (``_any_lives``), each coupling and each kind of start
against another way to the same value: the exact chain of times that are
made of stages, which the solver is not told of; plain integrals; and closed
forms."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import dblquad, quad

from repyability import (
    BetaFactor,
    Cascade,
    CCFGroup,
    FunctionalDependency,
    NodeState,
    PerfectReliability,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import _any_lives, _first_failure
from repyability.tests.accuracy.chains import BesideOneAtRandom, Fixed
from repyability.tests.accuracy.unrepaired import Life

E = surv.Exponential.from_params
W = surv.Weibull.from_params
G = surv.Gamma.from_params
LN = surv.LogNormal.from_params
FIXED = surv.ExactEventTime.from_params

#: What the values are held to, unless asked closer.
RTOL = 1e-3


def spec(life, repair, **more):
    return {"reliability": life, "repairability": repair, **more}


def beside(units, needed=1, **options):
    """Units in parallel (``a``, ``b``, ...), so many of them needed."""
    names = "abcd"[: len(units)]
    return RepairableRBD(
        [("s", n) for n in names] + [(n, "t") for n in names],
        dict(zip(names, units)),
        k={"t": needed} if needed > 1 else None,
        **options,
    )


def two_pairs(units, dependencies):
    """``a`` or ``b``, and then ``c`` or ``d``."""
    edges = [("s", "a"), ("s", "b"), ("a", "m"), ("b", "m")]
    edges += [("m", "c"), ("m", "d"), ("c", "t"), ("d", "t")]
    components = {**dict(zip("abcd", units)), "m": PerfectReliability}
    return RepairableRBD(edges, components, dependencies=dependencies)


# -- couplings: the exact chain of stages, and the same not told of them -----

U = spec(G([3, 0.01]), G([2, 0.2]))
V = spec(G([2, 0.02]), E([0.1]))
X = spec(E([0.005]), G([2, 0.3]))
AT_RANDOM = spec(E([0.01]), E([0.2]))

COUPLED = {
    "two of three": lambda: beside([U, V, X], 2),
    "one crew": lambda: beside([U, V, X], repair_crews=1),
    "one crew, priorities": lambda: beside(
        [{**U, "priority": 0}, {**V, "priority": 2}, {**X, "priority": 1}],
        repair_crews=1,
    ),
    "alike, two crews": lambda: beside([V, V, V], repair_crews=2),
    "a delay to each job": lambda: beside(
        [U, V, X], repair_crews=1, crew_delay=E([0.5])
    ),
    "a call-out": lambda: beside(
        [V, V, X],
        repair_crews=1,
        call_out={"when_waiting": 2, "delay": E([0.5])},
    ),
    "a repair in no time": lambda: beside(
        [V, {**U, "repairability": FIXED([0.0])}]
    ),
    "runs on without another": lambda: two_pairs(
        [U, V, X, V], [FunctionalDependency("c", ["a"], effect="runs")]
    ),
    "stops without another": lambda: two_pairs(
        [U, V, X, V], [FunctionalDependency("c", ["a"], effect="stops")]
    ),
    "fails without another": lambda: two_pairs(
        [U, V, X, V], [FunctionalDependency("c", ["a"], effect="fails")]
    ),
    "wears faster without the other": lambda: beside(
        [U, V], dependencies=[Cascade("b", ["a"], 3.0)]
    ),
    "a shared cause": lambda: beside(
        [AT_RANDOM, AT_RANDOM, U],
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    ),
    "shocks": lambda: beside(
        [AT_RANDOM, AT_RANDOM, V],
        2,
        ccf_groups=[CCFGroup(["a", "b"], Shocks(0.002, 0.6))],
    ),
    "a standby pair": lambda: beside([{**AT_RANDOM, "standby": {}}, U]),
}
STATES = {
    "one crew": {"a": NodeState(alive=False)},
    "a delay to each job": {"b": NodeState(start_probability=0.7)},
    "two of three": {
        "a": NodeState(start_probability=0.9),
        "b": NodeState(start_probability=0.7),
    },
}


@pytest.mark.parametrize("case", sorted(COUPLED))
def test_a_coupling_against_the_chain_of_its_stages(case, monkeypatch):
    rbd, state = COUPLED[case](), STATES.get(case)
    times = np.array([5.0, 50.0, 300.0, 1000.0])
    small = len(rbd.components) < 5
    exact = rbd.first_failure_sf(times, state=state, rtol=1e-6)
    mean = rbd.mean_time_to_first_failure(state=state, rtol=1e-6)
    monkeypatch.setattr(_first_failure, "_own_phases", lambda *args: None)
    given = rbd.first_failure_sf(times, state=state)
    off = np.abs(given - exact) / np.minimum(exact, 1.0 - exact)
    assert off.max() <= RTOL
    if small:  # (and so quickly worked out)
        again = rbd.mean_time_to_first_failure(state=state)
        assert again == pytest.approx(mean, rel=RTOL)


# -- times near a repair's length: plain integrals ---------------------------


def test_fixed_repairs_near_their_length():
    # Both lives 1 - exp(-(x / 1000)^2), both repairs 8 h: the first two
    # failures within 8 h of each other, integrated in 30 digits (what a
    # third failure would add is 1e-8 of that).
    rbd = beside([spec(W([1000.0, 2.0]), FIXED([8.0]))] * 2)
    right = [2.55995904e-10, 4.09573787e-9, 9.89767604e-9, 1.97944675e-8]
    given = 1.0 - rbd.first_failure_sf([4.0, 8.0, 10.0, 12.0])
    np.testing.assert_allclose(given, right, rtol=2e-4)


def test_a_repair_of_one_of_two_lengths():
    # 2 h or 8 h, as likely: two failures within it of each other (the
    # answer jumps twice within a repair, not only at its end).
    life = W([1000.0, 2.0])
    lengths = surv.MixtureModel.from_params(
        surv.ExactEventTime, [[2.0], [8.0]], [0.5, 0.5]
    )

    def within(long, t):
        def second(y):
            first = life.ff(y) - life.ff(max(y - long, 0.0))
            return 2.0 * life.df(y) * first

        cuts = (0.0, min(long, t), t)
        return sum(
            quad(second, a, b, epsabs=0.0)[0]
            for a, b in zip(cuts[:-1], cuts[1:])
        )

    times = np.array([4.0, 8.0, 10.0, 12.0])
    given = 1.0 - beside([spec(life, lengths)] * 2).first_failure_sf(times)
    right = [0.5 * within(2.0, t) + 0.5 * within(8.0, t) for t in times]
    np.testing.assert_allclose(given, right, rtol=2e-4)


@pytest.mark.parametrize(
    "repair", [W([8.0, 8.0]), LN([2.0, 2.0]), G([0.3, 0.03])]
)
def test_times_shorter_than_a_repair(repair):
    # One fails at x and the other at y, before the first is back.
    scale = 1e3

    def both(t):
        value, _ = dblquad(
            lambda x, y: 8.0 * x * y / scale**4 * repair.sf(y - x),
            0.0,
            t,
            0.0,
            lambda y: y,
            epsabs=0.0,
            epsrel=1e-6,
        )
        return value

    rbd = beside([spec(W([scale, 2.0]), repair)] * 2)
    times = np.array([1.0, 3.0, 5.0, 8.0])
    given = 1.0 - rbd.first_failure_sf(times)
    np.testing.assert_allclose(given, [both(t) for t in times], rtol=RTOL)


def test_from_within_a_fixed_repair():
    # The first is back at 80 h, and until then the two last as long as the
    # other; the later values and the mean are the accuracy problem's, from
    # integrals.
    rbd = beside(
        [
            spec(W([1000.0, 2.0]), FIXED([100.0])),
            spec(E([0.002]), E([0.05])),
        ]
    )
    pair = BesideOneAtRandom(
        Life("weibull", (1000.0, 2.0)), Fixed(100.0), 0.002, 0.05, 20.0, True
    )
    state = {"a": NodeState(alive=False, down_for=20.0)}
    times = np.array([40.0, 80.0, 100.0, 1000.0])
    given = rbd.first_failure_sf(times, state=state)
    np.testing.assert_allclose(given[:2], np.exp(-0.002 * times[:2]), 1e-6)
    right = [pair.chances(t)[1] for t in times[2:]]
    np.testing.assert_allclose(given[2:], right, rtol=1e-4)
    mean = rbd.mean_time_to_first_failure(state=state)
    assert mean == pytest.approx(pair.mean(), rel=1e-4)


@pytest.mark.parametrize("spread", [5e-4, 0.05])
def test_a_repair_of_little_spread(spread):
    # All but fixed, and as quickly worked out.
    shape = spread**-2
    pair = BesideOneAtRandom(
        Life("weibull", (1000.0, 2.0)),
        Life("gamma", (shape, shape / 8.0)),
        1.0 / 700.0,
        1.0 / 9.0,
    )
    times = np.array([8.1, 1000.0])
    given = 1.0 - pair.rbd().first_failure_sf(times)
    right = [pair.chances(t)[0] for t in times]
    np.testing.assert_allclose(given, right, rtol=2e-4)


def test_a_guaranteed_life_that_then_fails_at_once():
    # Its failure rate is without bound as the 300 h end, and each life
    # after a repair has to come to them sharply. By 310 h the first of them
    # alone may have ended, with the other down then or before it is back.
    fails, mends = 1e-3, 0.1
    life, repair = W([1000.0, 0.6], gamma=300.0), G([2.0, 0.1])
    rbd = beside([spec(life, repair), spec(E([fails]), E([mends]))])

    def lost(x, t):
        both = fails + mends
        down = fails / both * -math.expm1(-both * x)
        later, _ = quad(
            lambda y: fails * math.exp(-fails * y) * repair.sf(y), 0.0, t - x
        )
        return down + (1.0 - down) * later

    t = 310.0
    right, _ = quad(lambda p: lost(life.qf(p), t), 0.0, life.ff(t))
    given = 1.0 - rbd.first_failure_sf(t)
    assert given == pytest.approx(right, rel=RTOL)
    # From the transforms of the accuracy problem.
    mean = rbd.mean_time_to_first_failure()
    pair = BesideOneAtRandom(
        Life("weibull", (1000.0, 0.6), offset=300.0),
        Life("gamma", (2.0, 0.1)),
        fails,
        mends,
    )
    assert mean == pytest.approx(pair.mean(), rel=RTOL)


@pytest.mark.parametrize(
    "life, repair, rates, age, t",
    [
        # At 43 times the mean it is 1.78e-5, most of it of one lognormal
        # life that has gone on ever since. The third level is 1.7e-3 off, as
        # it says itself, so the fourth, 6e-5 off, need not agree with it.
        (("lognormal", (5.2, 1.5)), (4.0, 0.02), (5e-4, 1e-3), 500.0, 1.8e5),
        # 7.76e-6, nearly all of it of the first life, which is exact.
        (("gamma", (0.5, 1e-3)), (4.0, 2.7e-4), (6e-3, 6.7e-5), 0.0, 1e4),
    ],
)
def test_a_small_chance_of_lasting_that_is_one_long_life(
    life, repair, rates, age, t
):
    pair = BesideOneAtRandom(
        Life(*life), Life("gamma", repair), *rates, begun=age
    )
    fails, mends = rates
    rbd = beside(
        [
            spec({"lognormal": LN, "gamma": G}[life[0]](life[1]), G(repair)),
            spec(E([fails]), E([mends])),
        ]
    )
    # (Long after, there is none: only rounding is left of the lives under way
    # then, less than none at times.)
    x = t * np.append(1.0, np.geomspace(700.0, 1e4, 8))
    given = rbd.first_failure_sf(x, state={"a": NodeState(age=age)})
    assert given[0] == pytest.approx(pair.chances(t)[1], rel=RTOL)
    assert np.all((given[1:] >= 0.0) & (given[1:] < 1e-15))


@pytest.mark.parametrize(
    "life, repair, rates, age, t",
    [
        # 2.55e-11, where two levels agree on 9.3e-12.
        (LN([7.28, 0.761]), FIXED([104.5]), (2.62e-4, 5.17e-4), 0.0, 274e3),
        # 3.43e-6, which the last level gives 1.2% off, and says so.
        (W([640.0, 0.53]), G([4.0, 0.02]), (8e-4, 1.8e-3), 500.0, 104e3),
    ],
)
def test_a_chance_that_rests_on_a_few_long_lives_is_refused(
    life, repair, rates, age, t
):
    fails, mends = rates
    rbd = beside([spec(life, repair), spec(E([fails]), E([mends]))])
    with pytest.raises(NotImplementedError, match="a few long lives") as e:
        rbd.first_failure_sf([1000.0, t], state={"a": NodeState(age=age)})
    assert "method='simulate'" in str(e.value)


def test_an_age_does_not_shorten_the_first_steps():
    # What is left of a life at 500 h is known to 1e-13 h, and no step has to
    # tell how it is rounded: one of 1e-12 h took hundreds more.
    rbd = beside([spec(LN([5.2, 1.5]), E([0.05]))] * 2)
    followed = _first_failure._Factored(
        rbd, {"a": NodeState(age=500.0), "b": NodeState()}
    )
    chain = followed.at(_any_lives.LEVELS[2]).chains[0]
    chain.chances(np.array([1e4]))
    assert 0 < len(chain.steps) < 200


def test_lives_that_take_too_much_work_are_refused(monkeypatch):
    # (As those of a spread of 90 do, after a minute or so.)
    monkeypatch.setattr(_any_lives, "_WORK", 10_000_000)
    rbd = beside([spec(LN([7.0, 3.0]), LN([2.0, 0.5]))] * 2)
    with pytest.raises(NotImplementedError, match="so wide a spread") as e:
        rbd.mean_time_to_first_failure()
    assert "first_failure_bounds" in str(e.value)


# -- closed forms ------------------------------------------------------------


def test_down_at_the_start():
    unit = spec(W([1000.0, 2.0]), LN([2.0, 0.5]))
    down = NodeState(alive=False, down_for=3.0)
    rbd, state = beside([unit, unit]), {"a": down, "b": down}
    assert list(rbd.first_failure_sf([0.0, 100.0], state=state)) == [0.0, 0.0]
    assert rbd.mean_time_to_first_failure(state=state) == 0.0


def test_from_ages_with_no_repair_in_time():
    # Each has failed or not by its own life, from its age.
    lives = [LN([7.0, 0.5]), G([0.3, 1e-3])]
    ages = [400.0, 20.0]
    rbd = beside([spec(life, E([1e-12])) for life in lives])
    state = {n: NodeState(age=a) for n, a in zip("ab", ages)}
    t = np.array([1e-3, 10.0, 300.0, 3000.0])
    a, b = (
        (life.ff(age + t) - life.ff(age)) / life.sf(age)
        for life, age in zip(lives, ages)
    )
    given = 1.0 - rbd.first_failure_sf(t, state=state)
    np.testing.assert_allclose(given, a * b, rtol=RTOL)


def test_speeds_that_change_only_once_it_has_failed():
    # The system needs all three, so it lasts as long as each in its own
    # time, and by early times has hardly ever failed.
    lives = {
        "s": G([2.2, 0.0032]),
        "a": G([3.3, 0.0072]),
        "b": G([1.8, 0.0016]),
    }
    rbd = RepairableRBD(
        [("in", "a"), ("a", "b"), ("b", "out")],
        {
            "s": {"reliability": lives["s"], "repairability": "instant"},
            "a": spec(lives["a"], E([0.05])),
            "b": spec(lives["b"], E([0.05])),
        },
        dependencies=[
            FunctionalDependency("s", ["a"], effect="stops"),
            FunctionalDependency("b", ["s"], effect="stops"),
            Cascade("s", ["b"], 6.0),
            Cascade(["b", "s"], ["a"], 4.4, k=2),
        ],
    )
    t = np.array([5.0, 20.0])
    right = -np.expm1(-sum(life.Hf(t) for life in lives.values()))
    given = 1.0 - rbd.first_failure_sf(t)
    np.testing.assert_allclose(given, right, rtol=RTOL)


def test_a_wear_out_pair_long_in_service():
    # Early on each fails at the rate h(t) = b / e (t / e)^(b - 1), and the
    # pair at 2 h(t)^2 E[Y]; long after, once in E[X]^2 / (2 E[Y]), beside
    # which a life more or less (1.3e-3 of it) is little.
    eta, shape = 50000.0, 1.5
    life, repair = W([eta, shape]), LN([math.log(24.0), 0.6])
    rbd = beside([spec(life, repair)] * 2)
    x, y = life.mean(), repair.mean()
    t = 1000.0
    early = 2.0 * y * (shape / eta) ** 2 * t**2 / (2.0 * eta)
    assert 1.0 - rbd.first_failure_sf(t) == pytest.approx(early, rel=0.03)
    mean = rbd.mean_time_to_first_failure()
    assert mean == pytest.approx(x * x / (2.0 * y), rel=2e-3)
    # Within its bracket at every time.
    times = [100.0, 1000.0, 8760.0, 87600.0]
    bounds = rbd.first_failure_bounds(times)
    given = rbd.first_failure_sf(times)
    assert np.all(given >= bounds.lower - 1e-3 * (1.0 - bounds.lower))
    assert np.all(given <= bounds.upper)


def test_three_that_wear_out_against_their_bracket():
    # Three of which one is enough, 8 h repairs: once too many phases.
    rbd = beside([spec(W([1000.0, 2.0]), FIXED([8.0]))] * 3)
    times = np.array([100.0, 1000.0, 5000.0])
    given = 1.0 - rbd.first_failure_sf(times)
    bounds = rbd.first_failure_bounds(times)
    failures = 1.0 - bounds.lower
    assert np.all(given <= failures * (1.0 + RTOL))
    # (They hardly fail twice by then.)
    np.testing.assert_allclose(given, failures, rtol=0.02)


def test_two_that_load_each_other():
    # A mixture of two Weibull lives beside an exponential one that cannot
    # fail at first, each wearing faster once alone. (By quadrature over
    # when the first of them fails.)
    mixed = surv.MixtureModel.from_params(
        surv.Weibull,
        [[5503.287, 1.46265755], [1156.4147, 1.73950612]],
        [0.17355705, 0.82644295],
    )
    late = E([0.001472906283140733], gamma=531.1235924384654)
    rbd = beside(
        [spec(mixed, E([1e-12])), spec(late, E([1e-12]))],
        dependencies=[
            Cascade("b", ["a"], 7.253375620200534),
            Cascade("a", ["b"], 5.872143789269148),
        ],
    )
    given = 1.0 - rbd.first_failure_sf(182.72608106167272)
    assert given == pytest.approx(0.0034847902, rel=RTOL)


# -- what a value rests on ----------------------------------------------------


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_value_depends_on_the_unit_of_time(unit):
    def values(unit):
        life = W([1000.0 * unit, 2.0])
        repair = LN([math.log(8.0 * unit), 0.5])
        rbd = beside([spec(life, repair)] * 2)
        times = np.array([10.0, 1000.0]) * unit
        mean = rbd.mean_time_to_first_failure() / unit
        return np.append(1.0 - rbd.first_failure_sf(times), mean)

    np.testing.assert_allclose(values(unit), values(1.0), rtol=1e-5)
