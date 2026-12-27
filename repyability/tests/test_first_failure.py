"""Reliability and mean time to the first system failure of a repairable
diagram (``first_failure_sf``, ``mean_time_to_first_failure``).

Checked against closed forms (a parallel pair's mean, birth-death chains
written out by hand and exponentiated with scipy's ``expm``, a series'
product), against ``NonRepairableRBD`` where no repair can matter, and
against seeded simulations."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import (
    BetaFactor,
    CCFGroup,
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params

LAM, MU = 0.01, 0.1
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
TRIPLE = [("s", n) for n in "abc"] + [(n, "t") for n in "abc"]
TIMES = np.array([0.0, 30.0, 100.0, 300.0, 1000.0])


def unit(life=None, repair=None):
    return {
        "reliability": life or E([LAM]),
        "repairability": repair or E([MU]),
    }


def pair(**kwargs):
    return RepairableRBD(PAIR, {"a": unit(), "b": unit()}, **kwargs)


def survival(generator, start, times):
    """p(0) exp(T t) 1 for the up-states' sub-generator T."""
    return np.array([(start @ expm(generator * t)).sum() for t in times])


@pytest.mark.parametrize("crews", [None, 1, 2])
def test_a_parallel_pair_has_the_closed_form_mean(crews):
    # (3 lam + mu) / (2 lam^2): the same with one crew or two, as the
    # second unit is only ever down while the first is up.
    expected = (3 * LAM + MU) / (2 * LAM**2)
    assert pair(repair_crews=crews).mean_time_to_first_failure() == (
        pytest.approx(expected, rel=1e-12)
    )


@pytest.mark.parametrize("crews", [None, 1])
def test_a_parallel_pair_survival_is_the_matrix_exponential(crews):
    generator = np.array([[-2 * LAM, 2 * LAM], [MU, -(LAM + MU)]])
    expected = survival(generator, np.array([1.0, 0.0]), TIMES)
    got = pair(repair_crews=crews).first_failure_sf(TIMES)
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-14)


def test_a_pair_started_with_one_unit_down():
    generator = np.array([[-2 * LAM, 2 * LAM], [MU, -(LAM + MU)]])
    state = {"a": NodeState(alive=False)}
    got = pair().first_failure_sf(TIMES, state=state)
    np.testing.assert_allclose(
        got, survival(generator, np.array([0.0, 1.0]), TIMES), rtol=1e-11
    )
    # By hand: m1 = 1 / (lam + mu) + mu / (lam + mu) * (1 / (2 lam) + m1).
    assert pair().mean_time_to_first_failure(state=state) == pytest.approx(
        600.0, rel=1e-12
    )


def test_both_units_down_at_the_start_is_a_failure():
    state = {"a": NodeState(alive=False), "b": NodeState(alive=False)}
    assert pair().first_failure_sf([0.0, 10.0], state=state).tolist() == [
        0.0,
        0.0,
    ]
    assert pair().mean_time_to_first_failure(state=state) == 0.0


@pytest.mark.parametrize("crews, repair_rate", [(None, "scaled"), (1, "flat")])
def test_three_in_parallel_is_a_birth_death_chain(crews, repair_rate):
    # States 0, 1, 2 units down; the third failure is the system's.
    def mu(k):
        return k * MU if repair_rate == "scaled" else MU

    generator = np.array(
        [
            [-3 * LAM, 3 * LAM, 0.0],
            [mu(1), -(2 * LAM + mu(1)), 2 * LAM],
            [0.0, mu(2), -(LAM + mu(2))],
        ]
    )
    rbd = RepairableRBD(TRIPLE, {n: unit() for n in "abc"}, repair_crews=crews)
    start = np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        rbd.first_failure_sf(TIMES),
        survival(generator, start, TIMES),
        rtol=1e-10,
        atol=1e-14,
    )
    mean = start @ np.linalg.solve(-generator, np.ones(3))
    assert rbd.mean_time_to_first_failure() == pytest.approx(mean, rel=1e-11)


@pytest.mark.parametrize("crews", [None, 1])
@pytest.mark.parametrize(
    "units, rate", [(2, 1e-9), (3, 1e-8), (4, 1e-6), (5, 1e-4)]
)
def test_the_mean_of_units_that_are_seldom_all_down(units, rate, crews):
    # Each is repaired at 1. From k of them down to k + 1 takes, on average,
    # T_k = (1 + repairs * T_(k - 1)) / failures, a sum with nothing taken
    # away. (One linear solve gave the four units a mean below 0.)
    mean = step = 0.0
    for k in range(units):
        repairs = min(k, crews or units)
        step = (1.0 + repairs * step) / ((units - k) * rate)
        mean += step
    names = range(units)
    rbd = RepairableRBD(
        [("s", n) for n in names] + [(n, "t") for n in names],
        {n: unit(E([rate]), E([1.0])) for n in names},
        repair_crews=crews,
    )
    assert rbd.mean_time_to_first_failure() == pytest.approx(mean, rel=1e-11)


@pytest.mark.parametrize("hour", [1.0, 1 / 8766, 3600.0, 3.6e9])
def test_a_rare_first_failure_in_any_unit_of_time(hour):
    # A pair of one failure in 1e9 h a unit and repairs of 8 h, in hours,
    # years, seconds and microseconds.
    fails, repaired = 1e-9 / hour, 0.125 / hour
    both = unit(E([fails]), E([repaired]))
    rbd = RepairableRBD(PAIR, {"a": both, "b": both})
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        (3 * fails + repaired) / (2 * fails**2), rel=1e-11
    )
    # By 1e6 h the pair has failed with a chance of 1.6e-11: the chain of
    # two states by the roots of its equation.
    total, product = 3 * fails + repaired, 2 * fails**2
    apart = math.sqrt(total**2 - 4 * product)
    fast = (total + apart) / 2
    slow, t = product / fast, 1e6 * hour
    failed = (
        slow * math.expm1(-fast * t) - fast * math.expm1(-slow * t)
    ) / apart
    assert failed == pytest.approx(1.6e-11, rel=1e-3)
    assert 1.0 - rbd.first_failure_sf(t) == pytest.approx(failed, abs=2e-16)


@pytest.mark.parametrize("alone", [0.0, 1e-9])
def test_rates_far_apart_over_a_long_time(alone):
    """A pair with a repair an hour and a failure in 10,000 years, over up
    to 100 of those: by the two rates its chain settles at. And with a unit
    in line that fails alone, repaired in four months."""
    lam, mu = 1.14e-8, 1.0
    unit_of = {"a": unit(E([lam]), E([mu])), "b": unit(E([lam]), E([mu]))}
    edges = PAIR
    if alone:
        edges = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]
        unit_of["c"] = unit(E([alone]), E([1 / 2900]))
    rbd = RepairableRBD(edges, unit_of, repair_crews=1)
    fast = (3 * lam + mu + math.sqrt((3 * lam + mu) ** 2 - 8 * lam**2)) / 2
    slow = 2 * lam**2 / fast
    times = np.array([0.0, 1.0, 8766.0, 8766e4, 8766e6])
    failed = slow * np.expm1(-fast * times) - fast * np.expm1(-slow * times)
    failed /= fast - slow
    lasts = (1 - failed) * np.exp(-alone * times)
    found = rbd.first_failure_sf(times)
    np.testing.assert_allclose(found, lasts, rtol=1e-9)
    route = rbd.analysis_routes()["first_failure_sf"]
    assert (route.solver, route.may_refuse) == ("chain", "")


def test_a_large_chain_says_that_a_time_may_be_too_long():
    names = [f"u{i}" for i in range(10)]
    many = RepairableRBD(
        [("s", n) for n in names] + [(n, "t") for n in names],
        {n: unit(E([1e-7]), E([1.0])) for n in names},
    )
    route = many.analysis_routes()["first_failure_sf"]
    assert "more than 512 states" in route.may_refuse
    with pytest.raises(NotImplementedError, match="too far apart"):
        many.first_failure_sf(1e9)
    assert many.first_failure_sf(1e3) == pytest.approx(1.0, abs=1e-15)


def test_the_mean_of_pairs_in_line_with_each_other_and_a_unit():
    # Each pair, a unit of a two-stage life (left at 0.02) beside one of an
    # exponential life, is worked out on its own and the system's survival
    # integrated: against the one chain of all three parts.
    def generator(fails, mended, other, back):
        """New, or worn, or down, or new or worn with the other down."""
        moves = np.zeros((5, 5))
        for i, j, rate in [
            (0, 1, fails),
            (1, 2, fails),
            (2, 0, mended),
            (3, 4, fails),
        ] + [(0, 3, other), (1, 4, other), (3, 0, back), (4, 1, back)]:
            moves[i, j] = rate
        out = [fails + other, fails + other, mended + other] + [
            fails + back
        ] * 2
        return moves - np.diag(out)

    pairs = [(0.02, 0.1, 0.01, 0.1), (0.02, 0.2, 0.005, 0.05)]
    lone, one = 0.0004, np.identity(5)
    first, second = (generator(*rates) for rates in pairs)
    whole = np.kron(first, one) + np.kron(one, second) - lone * np.identity(25)
    time = np.linalg.solve(-whole, np.ones(25))
    components = {"e": unit(E([lone]))}
    edges = [("s", 0), ("s", 1), (2, "e"), (3, "e"), ("e", "t")]
    edges += [(i, j) for i in (0, 1) for j in (2, 3)]
    for i, (fails, mended, other, back) in enumerate(pairs):
        staged = surv.Gamma.from_params([2.0, fails])
        components[2 * i] = unit(staged, E([mended]))
        components[2 * i + 1] = unit(E([other]), E([back]))
    rbd = RepairableRBD(edges, components)
    assert rbd.mean_time_to_first_failure() == pytest.approx(time[0], rel=1e-8)


def test_a_series_of_weibulls_is_the_non_repairable_reliability():
    lives = {"a": W([100.0, 2.0]), "b": W([150.0, 1.5]), "c": E([0.002])}
    edges = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")]
    repairable = RepairableRBD(
        edges, {n: unit(life) for n, life in lives.items()}
    )
    plain = NonRepairableRBD(edges, lives)
    x = np.array([5.0, 40.0, 120.0, 300.0])
    np.testing.assert_allclose(
        repairable.first_failure_sf(x), plain.sf(x), rtol=1e-12
    )
    assert repairable.mean_time_to_first_failure() == pytest.approx(
        plain.mean(), rel=1e-9
    )


def test_a_series_conditions_on_its_components_ages():
    lives = {"a": W([100.0, 2.0]), "b": W([150.0, 1.5])}
    edges = [("s", "a"), ("a", "b"), ("b", "t")]
    rbd = RepairableRBD(edges, {n: unit(life) for n, life in lives.items()})
    x = np.array([10.0, 60.0])
    age = 50.0
    expected = lives["a"].sf(age + x) / lives["a"].sf(age) * lives["b"].sf(x)
    np.testing.assert_allclose(
        rbd.first_failure_sf(x, state={"a": NodeState(age=age)}),
        expected,
        rtol=1e-12,
    )


def test_a_series_of_exponentials_started_stationary():
    # Through the Markov chain: each unit is up with its long-run
    # availability, and fails at its rate.
    rates = {"a": 0.01, "b": 0.03}
    edges = [("s", "a"), ("a", "b"), ("b", "t")]
    rbd = RepairableRBD(edges, {n: unit(E([r])) for n, r in rates.items()})
    x = np.array([0.0, 20.0, 80.0])
    expected = np.ones(3)
    for rate in rates.values():
        expected = expected * (MU / (rate + MU)) * np.exp(-rate * x)
    got = rbd.first_failure_sf(x, state="stationary")
    np.testing.assert_allclose(got, expected, rtol=1e-11)
    assert rbd.mean_time_to_first_failure(state="stationary") == (
        pytest.approx(
            (MU / (0.01 + MU)) * (MU / (0.03 + MU)) / 0.04, rel=1e-11
        )
    )


def test_a_pair_that_is_repaired_at_once_never_fails():
    rbd = RepairableRBD(
        PAIR,
        {n: unit(repair=surv.ExactEventTime.from_params([0.0])) for n in "ab"},
    )
    assert rbd.first_failure_sf([0.0, 1e4]).tolist() == [1.0, 1.0]
    assert rbd.mean_time_to_first_failure() == math.inf


def mended_at_once():
    """Diagrams with a unit ``a`` repaired in no time, which stops the
    system for an instant when it fails with the rest down: each with the
    rates between its states while the system has not failed, by hand (the
    first the one with every unit ready)."""
    lam, mu, beta, lone = LAM, MU, 0.2, 0.001
    a = {"reliability": E([lam]), "repairability": "instant"}
    # b up; b in its repair, when a's failure is the system's.
    beside_one = [[-lam, lam], [mu, -(mu + lam)]]
    yield "beside one", RepairableRBD(PAIR, {"a": a, "b": unit()}), beside_one
    for crews in (1, 2):
        rbd = RepairableRBD(PAIR, {"a": a, "b": unit()}, repair_crews=crews)
        yield f"with {crews} crews", rbd, beside_one
    # The crew called out for a mends it at once, with b still down.
    rbd = RepairableRBD(
        PAIR,
        {"a": a, "b": unit()},
        repair_crews=1,
        call_out={"when_waiting": 1, "fee": 1.0, "rate": 1.0},
    )
    yield "with a call-out crew", rbd, beside_one
    line = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]
    in_line = np.array(beside_one) - lone * np.eye(2)
    for crews in (None, 1, 2):
        rbd = RepairableRBD(
            line,
            {"a": a, "b": unit(), "c": unit(E([lone]))},
            repair_crews=crews,
        )
        yield f"in line with c, {crews} crews", rbd, in_line
    # Three side by side, one crew, and one more once two jobs wait. The
    # states: all up; b, or c, in its repair, alone, with a waiting for the
    # crew, or with the other waiting. From b's repair with a waiting, c's
    # failure calls the crew, which mends a at once: all three were down.
    rbd = RepairableRBD(
        TRIPLE,
        {"a": a, "b": unit(), "c": unit()},
        repair_crews=1,
        call_out={"when_waiting": 2, "fee": 1.0, "rate": 1.0},
    )
    crewed = np.zeros((7, 7))
    for source, target, rate in (
        (0, 1, lam), (0, 2, lam), (1, 0, mu), (2, 0, mu),
        (1, 3, lam), (2, 4, lam), (3, 0, mu), (4, 0, mu),
        (1, 5, lam), (2, 6, lam), (5, 2, mu), (6, 1, mu),
    ):  # fmt: skip
        crewed[source, target] = rate
    leaving = crewed.sum(axis=1) + lam * np.array([0, 0, 0, 1, 1, 1, 1])
    yield "waiting for a crew", rbd, crewed - np.diag(leaving)
    # b and c with a shared cause: none, one and both down.
    rbd = RepairableRBD(
        TRIPLE,
        {"a": a, "b": unit(), "c": unit()},
        ccf_groups=[CCFGroup(["b", "c"], BetaFactor(beta))],
    )
    own, both = 2 * (1 - beta) * lam, beta * lam
    yield "beside a shared cause", rbd, [
        [-(own + both), own, both],
        [mu, -(mu + lam), lam],
        [0.0, 2 * mu, -(2 * mu + lam)],
    ]
    # A standby pair: a unit ready behind the one operating, none, and
    # both in their repairs.
    rbd = RepairableRBD(
        PAIR, {"a": a, "b": unit() | {"standby": {"units": 2}}}
    )
    yield "beside a standby pair", rbd, [
        [-lam, lam, 0.0],
        [mu, -(mu + lam), lam],
        [0.0, 2 * mu, -(2 * mu + lam)],
    ]
    # a's life in two stages, at rate lam each: (its stage, b up or down).
    staged = {
        "reliability": surv.Gamma.from_params([2.0, lam]),
        "repairability": "instant",
    }
    yield "a life in stages", RepairableRBD(
        PAIR, {"a": staged, "b": unit()}
    ), [
        [-2 * lam, lam, lam, 0.0],
        [mu, -(mu + lam), 0.0, lam],
        [lam, 0.0, -2 * lam, lam],
        [0.0, 0.0, mu, -(mu + lam)],
    ]


@pytest.mark.parametrize(
    "rbd, generator",
    [pytest.param(*case[1:], id=case[0]) for case in mended_at_once()],
)
def test_a_failure_mended_at_once_is_the_first_all_the_same(rbd, generator):
    generator = np.array(generator)
    start = np.eye(len(generator))[0]
    expected = survival(generator, start, TIMES)
    np.testing.assert_allclose(
        rbd.first_failure_sf(TIMES), expected, rtol=1e-10
    )
    mean = start @ np.linalg.solve(-generator, np.ones(len(generator)))
    assert rbd.mean_time_to_first_failure() == pytest.approx(mean, rel=1e-10)
    bounds = rbd.first_failure_bounds(TIMES)
    assert np.all(bounds.lower <= expected + 1e-12)
    assert np.all(bounds.upper >= expected - 1e-12)


def test_a_failure_mended_at_once_from_the_long_run():
    a = {"reliability": E([LAM]), "repairability": "instant"}
    rbd = RepairableRBD(PAIR, {"a": a, "b": unit()})
    generator = np.array([[-LAM, LAM], [MU, -(MU + LAM)]])
    start = np.array([MU, LAM]) / (MU + LAM)
    np.testing.assert_allclose(
        rbd.first_failure_sf(TIMES, state="stationary"),
        survival(generator, start, TIMES),
        rtol=1e-10,
    )


def test_repairs_help_a_redundant_pair_but_not_a_series():
    repaired, never = pair(), NonRepairableRBD(
        PAIR, {n: E([LAM]) for n in "ab"}
    )
    assert repaired.first_failure_sf(300.0) > never.sf(300.0)
    assert repaired.mean_time_to_first_failure() > never.mean()


def test_the_simulation_agrees_with_the_exact_values():
    exact = pair().first_failure_sf(TIMES[1:])
    simulated = pair().first_failure_sf(
        TIMES[1:],
        method="simulate",
        t_simulation=1000.0,
        mc_samples=20_000,
        seed=1,
    )
    error = np.sqrt(exact * (1 - exact) / 20_000)
    assert np.all(np.abs(simulated - exact) < 4 * error)


def test_a_simulated_system_down_at_the_start_has_failed():
    """At 0, though its history holds no failure there: the system is down
    from the start of it."""
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit(), "b": unit()}
    )
    state = {"a": NodeState(alive=False)}
    run = {"state": state, "method": "simulate", "mc_samples": 50, "seed": 1}
    assert np.all(rbd.first_failure_sf(TIMES, state=state) == 0.0)
    assert np.all(rbd.first_failure_sf(TIMES, **run) == 0.0)
    assert rbd.mean_time_to_first_failure(state=state) == 0.0
    mean = rbd.mean_time_to_first_failure(t_simulation=1000.0, **run)
    assert mean.estimate == mean.standard_error == 0.0


def test_the_simulated_mean_covers_the_exact_one():
    with pytest.warns(UserWarning, match="lower bound"):
        estimate = pair().mean_time_to_first_failure(
            method="simulate", t_simulation=3000.0, mc_samples=5000, seed=2
        )
    # The mean of min(T, 3000): a lower bound of 650, close to
    # the restricted mean worked out from the survival function.
    grid = np.linspace(0.0, 3000.0, 3001)
    values = pair().first_failure_sf(grid)
    restricted = float(np.sum((values[1:] + values[:-1]) / 2 * np.diff(grid)))
    assert estimate.lower < restricted < estimate.upper


def test_a_redundant_structure_with_weibull_lives_agrees_with_simulation():
    # Followed as phases (see test_first_failure_phases.py); the
    # simulation is still there on request.
    rbd = RepairableRBD(PAIR, {n: unit(W([100.0, 2.0])) for n in "ab"})
    exact = rbd.first_failure_sf([50.0, 150.0])
    value = rbd.first_failure_sf(
        [50.0, 150.0],
        method="simulate",
        t_simulation=150.0,
        mc_samples=2000,
        seed=3,
    )
    never = NonRepairableRBD(PAIR, {n: W([100.0, 2.0]) for n in "ab"})
    assert np.all(value >= never.sf([50.0, 150.0]) - 0.03)
    assert np.all(exact >= never.sf([50.0, 150.0]))
    assert np.all(np.abs(value - exact) <= 0.04)


def test_what_the_exact_values_do_not_cover_is_refused_with_a_reason():
    scheduled = {
        "reliability": E([LAM]),
        "repairability": E([MU]),
        "repair": {"model": "kijima1", "q": 0.5},
    }
    rbd = RepairableRBD(PAIR, {"a": scheduled, "b": unit()})
    with pytest.raises(NotImplementedError, match="imperfect repair"):
        rbd.first_failure_sf(10.0)


def test_options_and_times_are_checked():
    with pytest.raises(ValueError, match="only with method='simulate'"):
        pair().first_failure_sf(10.0, mc_samples=10)
    with pytest.raises(ValueError, match="non-negative"):
        pair().first_failure_sf(-1.0)
    with pytest.raises(ValueError, match="method"):
        pair().first_failure_sf(1.0, method="guess")
    with pytest.raises(ValueError, match="t_simulation"):
        pair().mean_time_to_first_failure(method="simulate")


def test_a_scalar_time_gives_a_float():
    assert isinstance(pair().first_failure_sf(10.0), float)


def test_a_cross_linked_diagram_against_a_chain_written_out_by_hand():
    # Five independent units; paths a-c, b-d and a-e-d. The chain over
    # which units are down is built here from the paths alone.
    edges = [
        ("s", "a"),
        ("s", "b"),
        ("a", "c"),
        ("b", "d"),
        ("a", "e"),
        ("e", "d"),
        ("c", "t"),
        ("d", "t"),
    ]
    lam = {"a": 0.01, "b": 0.02, "c": 0.015, "d": 0.01, "e": 0.03}
    mu = {"a": 0.2, "b": 0.1, "c": 0.15, "d": 0.2, "e": 0.05}
    rbd = RepairableRBD(edges, {n: unit(E([lam[n]]), E([mu[n]])) for n in lam})
    names = sorted(lam)
    paths = [{"a", "c"}, {"b", "d"}, {"a", "e", "d"}]

    def up(down):
        return any(not (p & down) for p in paths)

    states = [
        frozenset(n for i, n in enumerate(names) if mask >> i & 1)
        for mask in range(2 ** len(names))
    ]
    working = [i for i, st in enumerate(states) if up(st)]
    index = {st: i for i, st in enumerate(states)}
    q = np.zeros((len(states), len(states)))
    for st, i in index.items():
        for n in names:
            j = index[st ^ {n}]
            q[i, j] += mu[n] if n in st else lam[n]
        q[i, i] = -q[i].sum()
    t = q[np.ix_(working, working)]
    start = np.zeros(len(working))
    start[working.index(index[frozenset()])] = 1.0
    x = np.array([10.0, 100.0, 500.0])
    np.testing.assert_allclose(
        rbd.first_failure_sf(x),
        survival(t, start, x),
        rtol=1e-10,
    )
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        start @ np.linalg.solve(-t, np.ones(len(working))), rel=1e-10
    )
