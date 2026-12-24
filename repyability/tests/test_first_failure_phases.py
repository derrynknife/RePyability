"""The first system failure of a redundant repairable diagram whose
lives or repairs are not exponential, followed as phases
(``_phase_type``; ``first_failure_sf``, ``mean_time_to_first_failure``).

Checked against chains written out by hand (of Erlang lives, whose
phases are exact, and of lives and repairs that take one of several
routes, which are followed as any other's), against the bracket of
``first_failure_bounds``, against seeded simulations, and for what the
accuracy asked for (``rtol``) promises."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import block_diag, expm

from repyability import NodeState, RepairableRBD
from repyability.rbd import _first_failure, _phase_type

E = surv.Exponential.from_params
W = surv.Weibull.from_params
G = surv.Gamma.from_params
LN = surv.LogNormal.from_params

PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
TIMES = np.array([20.0, 50.0, 100.0, 150.0])
RTOL = 1e-3


def pair(life, repair, **options):
    unit = {"reliability": life, "repairability": repair}
    return RepairableRBD(PAIR, {"a": unit, "b": unit}, **options)


def failing(rbd, times=TIMES, **options):
    return 1.0 - rbd.first_failure_sf(times, **options)


def accuracy(failing, rtol=RTOL):
    """What ``rtol`` promises of each probability of failing, and of not."""
    most = np.maximum(failing, 1e-3 * np.max(failing))
    return rtol * np.minimum(most, 1.0 - failing)


# -- exact phases -------------------------------------------------------------

BETA, MU = 0.02, 0.1


def erlang_unit():
    """One unit of Erlang-2 life (rate BETA a phase) and exponential
    repair: its generator over (first phase, second phase, in repair)."""
    return np.array(
        [
            [-BETA, BETA, 0.0],
            [0.0, -BETA, BETA],
            [MU, 0.0, -MU],
        ]
    )


def erlang_pair():
    """The pair's generator over the states with a unit up, by hand: the
    Kronecker sum of the units', less the state with both in repair."""
    one = erlang_unit()
    both = np.kron(one, np.eye(3)) + np.kron(np.eye(3), one)
    return both[:8, :8]


def test_an_erlang_pair_is_the_chain_written_out_by_hand():
    rbd = pair(G([2, BETA]), E([MU]))
    assert _first_failure._require_exact(rbd) == _first_failure.AS_PHASES
    t = erlang_pair()
    start = np.zeros(8)
    start[0] = 1.0
    by_hand = np.array([(start @ expm(t * x)).sum() for x in TIMES])
    np.testing.assert_allclose(
        rbd.first_failure_sf(TIMES), by_hand, rtol=1e-10
    )
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        start @ np.linalg.solve(-t, np.ones(8)), rel=1e-10
    )
    # Exact phases need no levels: the accuracy asked for changes nothing.
    assert np.array_equal(
        rbd.first_failure_sf(TIMES, rtol=1e-2),
        rbd.first_failure_sf(TIMES, rtol=1e-6),
    )


def test_an_aged_erlang_unit_starts_in_its_phases_at_that_age():
    # At age a, an Erlang-2 life is in its second phase with probability
    # BETA a / (1 + BETA a). The phases of what is left of it are an
    # approximation, held to rtol.
    age = 60.0
    second = BETA * age / (1.0 + BETA * age)
    t = erlang_pair()
    start = np.zeros(8)
    start[0], start[3] = 1.0 - second, second
    by_hand = np.array([(start @ expm(t * x)).sum() for x in TIMES])
    rbd = pair(G([2, BETA]), E([MU]))
    state = {"a": NodeState(age=age)}
    value = rbd.first_failure_sf(TIMES, state=state)
    assert np.all(np.abs(value - by_hand) <= accuracy(1.0 - by_hand))
    assert rbd.mean_time_to_first_failure(state=state) == pytest.approx(
        start @ np.linalg.solve(-t, np.ones(8)), rel=RTOL
    )


def test_a_unit_down_at_the_start_is_in_its_repair():
    rbd = pair(G([2, BETA]), E([MU]))
    t = erlang_pair()
    start = np.zeros(8)
    start[6] = 1.0  # (in repair, first phase)
    by_hand = np.array([(start @ expm(t * x)).sum() for x in TIMES])
    np.testing.assert_allclose(
        rbd.first_failure_sf(TIMES, state={"a": NodeState(alive=False)}),
        by_hand,
        rtol=1e-10,
    )
    down = {n: NodeState(alive=False) for n in "ab"}
    assert rbd.first_failure_sf(10.0, state=down) == 0.0
    assert rbd.mean_time_to_first_failure(state=down) == 0.0


# -- phases that approximate -------------------------------------------------

CASES = {
    "weibull": lambda: pair(W([100.0, 2.0]), W([10.0, 2.0])),
    "lognormal": lambda: pair(LN([math.log(100.0), 0.5]), E([0.1])),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_values_lie_in_the_bracket_to_their_accuracy(case):
    rbd = CASES[case]()
    value = rbd.first_failure_sf(TIMES)
    bounds = rbd.first_failure_bounds(TIMES)
    slack = accuracy(1.0 - value)
    assert np.all(value >= bounds.lower - slack)
    assert np.all(value <= bounds.upper + slack)
    assert (
        rbd.mean_time_to_first_failure()
        >= rbd.mean_time_to_first_failure_bound()
    )


@pytest.mark.parametrize("case, seed", [("weibull", 11), ("lognormal", 12)])
def test_the_values_against_seeded_simulations(case, seed):
    rbd = CASES[case]()
    n = 200_000
    value = rbd.first_failure_sf(TIMES)
    simulated = rbd.first_failure_sf(
        TIMES, method="simulate", mc_samples=n, seed=seed
    )
    error = np.sqrt(value * (1.0 - value) / n)
    assert np.all(np.abs(simulated - value) <= 4.0 * error)


def test_one_crew_for_two_units_against_seeded_simulations():
    rbd = pair(W([100.0, 2.0]), LN([math.log(10.0), 0.5]), repair_crews=1)
    n = 200_000
    value = rbd.first_failure_sf(TIMES)
    simulated = rbd.first_failure_sf(
        TIMES, method="simulate", mc_samples=n, seed=13
    )
    error = np.sqrt(value * (1.0 - value) / n)
    assert np.all(np.abs(simulated - value) <= 4.0 * error)
    # Waiting for the one crew, the pair fails sooner than with two.
    assert np.all(value[1:] < CASES["weibull"]().first_failure_sf(TIMES)[1:])


def test_a_tighter_accuracy_moves_the_value_less(monkeypatch):
    # The Erlang pair with its lives taken as any other life's, as
    # mixtures of Erlangs on a grid, against its own chain by hand.
    own = _phase_type.exact
    monkeypatch.setattr(
        _phase_type,
        "exact",
        lambda model: None if len(np.ravel(model.params)) > 1 else own(model),
    )
    rbd = pair(G([2, BETA]), E([MU]))
    t = erlang_pair()
    start = np.zeros(8)
    start[0] = 1.0
    reference = 1.0 - np.array([(start @ expm(t * x)).sum() for x in TIMES])
    mean = start @ np.linalg.solve(-t, np.ones(8))
    errors, mean_errors = [], []
    for rtol in (1e-2, 1e-3, 1e-4):
        value = failing(rbd, rtol=rtol)
        errors.append(np.max(np.abs(value - reference) / reference))
        assert errors[-1] <= rtol
        mean_errors.append(
            abs(rbd.mean_time_to_first_failure(rtol=rtol) - mean)
        )
        assert mean_errors[-1] <= rtol * mean
    assert errors[2] < errors[0]
    assert mean_errors[2] < mean_errors[0]


def grids_taken(monkeypatch):
    """The grids the chains are built on from here on, as they are."""
    taken = []
    built = _first_failure._Factored

    def counted(rbd, states, grid):
        taken.append(grid)
        return built(rbd, states, grid)

    monkeypatch.setattr(_first_failure, "_Factored", counted)
    return taken


def test_the_levels_stop_at_the_accuracy_asked_for(monkeypatch):
    rbd = pair(W([100.0, 2.0]), E([0.1]))
    taken = grids_taken(monkeypatch)
    rbd.first_failure_sf(100.0, rtol=1e-2)
    loose = [grid.level for grid in taken]
    taken.clear()
    rbd.first_failure_sf(100.0, rtol=1e-4)
    tight = [grid.level for grid in taken]
    assert _phase_type.FEWEST <= len(loose) < len(tight)
    for levels in (loose, tight):
        assert levels == list(_phase_type.LEVELS[: len(levels)])


def test_a_value_is_the_one_asked_alone(monkeypatch):
    # Times near each other share their chains; one far shorter has its
    # own, on a finer grid and followed no further than to it.
    rbd = pair(W([100.0, 1.5]), E([0.2]))
    taken = grids_taken(monkeypatch)
    times = [5.0, 100.0, 150.0]
    together = rbd.first_failure_sf(times)
    late, early = sorted({grid[1:3] for grid in taken}, reverse=True)
    assert 5.0 < late[0] <= 100.0 and late[1] == 150.0
    assert early[0] <= 5.0 == early[1]
    alone = [rbd.first_failure_sf([time])[0] for time in times]
    assert together == pytest.approx(alone, rel=1e-12)


def test_the_series_factors_are_chained_each_alone():
    wear, repair = W([100.0, 2.0]), E([0.1])
    unit = {"reliability": wear, "repairability": repair}
    last = {"reliability": W([400.0, 1.5]), "repairability": repair}
    edges = [
        ("s", "a"),
        ("s", "b"),
        ("a", "c"),
        ("b", "c"),
        ("c", "d"),
        ("c", "e"),
        ("d", "t"),
        ("e", "t"),
    ]
    rbd = RepairableRBD(
        edges, {"a": unit, "b": unit, "c": last, "d": unit, "e": unit}
    )
    one = pair(wear, repair).first_failure_sf(TIMES)
    alone = np.asarray(last["reliability"].sf(TIMES))
    value = rbd.first_failure_sf(TIMES)
    expected = one * one * alone
    assert np.all(np.abs(value - expected) <= 3 * accuracy(1 - expected))
    # The mean is the area under the product.
    grid = np.linspace(0.0, 2000.0, 4001)
    curve = rbd.first_failure_sf(grid)
    area = float(np.sum((curve[1:] + curve[:-1]) / 2 * np.diff(grid)))
    assert curve[-1] < 1e-6
    assert rbd.mean_time_to_first_failure() == pytest.approx(area, rel=2e-3)


def test_instant_repairs_start_a_new_life():
    rbd = pair(W([100.0, 2.0]), "instant")
    assert rbd.first_failure_sf(TIMES) == pytest.approx(1.0, abs=1e-12)
    assert rbd.mean_time_to_first_failure() == math.inf


# -- lives and repairs that take one of several routes ------------------------


def staged(routes):
    """A time that takes one of its ``routes``, ``(share, stages, rate)``:
    the chances of starting in each stage, and the rates between them."""
    starts, moves = [], []
    for share, stages, rate in routes:
        starts.append(np.append(share, np.zeros(stages - 1)))
        moves.append(rate * (np.eye(stages, k=1) - np.eye(stages)))
    return np.concatenate(starts), block_diag(*moves)


def routed_unit(life, repair):
    """A unit's rates between its stages, those of its life first, where
    it starts as new, and which it is up in."""
    (new, wear), (begun, mend) = staged(life), staged(repair)
    rates = np.block(
        [
            [wear, np.outer(-wear.sum(axis=1), begun)],
            [np.outer(-mend.sum(axis=1), new), mend],
        ]
    )
    up = np.arange(len(rates)) < len(new)
    return rates, np.append(new, np.zeros(len(begun))), up


def routed_pair(units):
    """The chain of two units in parallel until both are down, by hand:
    its rates between the states with one up, and where it starts."""
    (one, begin, up), (other, start, works) = (routed_unit(*u) for u in units)
    rates = np.kron(one, np.eye(len(other))) + np.kron(np.eye(len(one)), other)
    kept = (up[:, None] | works[None, :]).ravel()
    return rates[np.ix_(kept, kept)], np.kron(begin, start)[kept]


def mixture(routes):
    """The routes as a model, whose phases are not told."""
    shares, stages, rates = zip(*routes)
    return surv.MixtureModel.from_params(
        surv.Gamma,
        [[k, rate] for k, rate in zip(stages, rates)],
        list(shares),
    )


def routed(units):
    """The two units, as RePyability is given them."""
    return {
        name: {
            "reliability": mixture(life),
            "repairability": mixture(repair),
        }
        for name, (life, repair) in zip("ab", units)
    }


def steady(rate):
    return ((1.0, 1, rate),)


#: Pairs of units, each a life's and a repair's routes, and times.
ROUTED = {
    # Some units fail early, a unit put back beside one that is up most.
    "early failures": (
        [
            (((0.067, 1, 5.4e-3), (0.933, 1, 2.24e-3)), ((1.0, 2, 0.529),)),
            (((0.069, 1, 2.73e-2), (0.931, 1, 2.37e-3)), ((1.0, 2, 4.98),)),
        ],
        [1.0, 30.0, 300.0],
    ),
    # Where few pairs are left.
    "the last to fail": (
        [
            (((0.4, 1, 0.5), (0.6, 1, 0.1)), steady(1.0)),
            (steady(0.1), steady(1.0)),
        ],
        [1.0, 10.0, 100.0, 300.0, 400.0],
    ),
    # A life much the same from unit to unit, and one that is not.
    "wear": (
        [
            (
                ((0.5, 20, 0.02), (0.5, 28, 0.024)),
                ((0.3, 1, 0.1), (0.7, 3, 0.1)),
            ),
            (((1.0, 1, 1e-3),), steady(0.02)),
        ],
        [300.0, 2000.0],
    ),
    # Repairs far shorter than the lives.
    "quick repairs": (
        [
            (
                ((0.375, 1, 0.0445), (0.625, 1, 7.15e-4)),
                ((0.4, 1, 288.0), (0.6, 1, 72.0)),
            ),
            (steady(6.26e-4), steady(30.0)),
        ],
        [0.01, 1.0],
    ),
    # Two coarse grids agree at this time by accident, 0.3% off.
    "an accident": (
        [
            (((1.0, 5, 5e-3),), ((1.0, 2, 0.1),)),
            (steady(1 / 3000), steady(0.01)),
        ],
        [300.0],
    ),
}


@pytest.mark.parametrize("case", sorted(ROUTED))
def test_a_routed_pair_is_the_chain_written_out_by_hand(case):
    # Each life or repair that takes several routes is followed on a grid
    # of ages. That spread the failures of the first step over all of it,
    # and rounded a small chance of surviving away: values that the levels
    # agreed on were up to 2% off, and means 0.5%.
    units, times = ROUTED[case]
    rbd = RepairableRBD(PAIR, routed(units))
    rates, start = routed_pair(units)
    lasts = np.array([(start @ expm(rates * t)).sum() for t in times])
    fails = np.array([(start @ expm(rates * t) - start).sum() for t in times])
    value = rbd.first_failure_sf(times)
    assert np.all(np.abs(value - lasts) <= accuracy(-fails))
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        start @ np.linalg.solve(-rates, np.ones(len(start))), rel=RTOL
    )


def test_a_small_chance_of_failing_keeps_its_digits():
    # A few in a million million, which one less the chance of not failing
    # rounds: the pair's, and with a unit 10 h old in line with it.
    units, _ = ROUTED["early failures"]
    rates, start = routed_pair(units)
    last = {"reliability": W([3000.0, 3.0]), "repairability": E([1.0])}
    line = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {**routed(units), "c": last},
    )
    for time in (5e-4, 5e-3):
        pair_fails = (start - start @ expm(rates * time)).sum()
        value = RepairableRBD(PAIR, routed(units)).first_failure_sf(time)
        assert 1.0 - value == pytest.approx(pair_fails, rel=RTOL)
        last_fails = (300.0 * time + 30.0 * time**2 + time**3) / 3000.0**3
        value = line.first_failure_sf(time, state={"c": NodeState(age=10.0)})
        assert 1.0 - value == pytest.approx(pair_fails + last_fails, rel=RTOL)
    # Levels that differ by rounding alone do not keep one from settling.
    worn = RepairableRBD(PAIR, routed(ROUTED["wear"][0]))
    assert worn.first_failure_sf(100.0) == pytest.approx(1.0, abs=1e-14)


def test_units_that_may_never_fail():
    # A third of the lives go on for ever: a stage that is never left. So
    # may the system, and its mean time to a failure has no end.
    life, repair = ((0.7, 1, 0.01), (0.3, 1, 0.0)), steady(0.1)
    rbd = pair(E([0.01], lfp_p=0.7), E([0.1]))
    rates, start = routed_pair([(life, repair)] * 2)
    times = np.array([10.0, 100.0, 1000.0])
    lasts = np.array([(start @ expm(rates * t)).sum() for t in times])
    value = rbd.first_failure_sf(times)
    assert np.all(np.abs(value - lasts) <= accuracy(1.0 - lasts))
    assert rbd.mean_time_to_first_failure() == math.inf


def test_units_that_may_be_dead_on_arrival_are_refused():
    rbd = pair(W([100.0, 2.0], f0=0.05), E([0.1]))
    assert rbd.analysis_routes()["first_failure_sf"].route == "refused"
    for call in (
        lambda: rbd.first_failure_sf(10.0),
        lambda: rbd.mean_time_to_first_failure(),
    ):
        with pytest.raises(NotImplementedError, match="arrival") as error:
            call()
        assert "component 'a'" in str(error.value)
        assert "method='simulate'" in str(error.value)


# -- sizes and refusals -----------------------------------------------------


def test_a_small_diagram_takes_few_states():
    rbd = pair(W([100.0, 2.0]), E([0.1]))
    sizes = [
        _first_failure._Absorbing(
            rbd, {}, None, _phase_type.Grid(level, last=150.0)
        ).generator.shape[0]
        for level in (4, 8, 16, 32)
    ]
    # Each unit's life takes a number of phases about in proportion to the
    # level, so the pair's states grow about as its square.
    assert sizes == sorted(sizes)
    assert sizes[0] < 1_000
    assert sizes[3] < 40_000
    assert sizes[3] / sizes[2] < 5.0


def test_a_chain_too_large_is_refused_with_what_to_use_instead():
    unit = {"reliability": W([100.0, 2.0]), "repairability": W([10.0, 2.0])}
    names = "abcd"
    rbd = RepairableRBD(
        [("s", n) for n in names] + [(n, "t") for n in names],
        {n: unit for n in names},
    )
    for call in (
        lambda: rbd.first_failure_sf(10.0),
        lambda: rbd.mean_time_to_first_failure(),
    ):
        with pytest.raises(NotImplementedError, match="states") as error:
            call()
        assert "first_failure_bounds" in str(error.value)
        assert "method='simulate'" in str(error.value)
    assert rbd.analysis_routes()["first_failure_sf"].route == "refused"


def test_values_that_do_not_settle_say_how_far_they_agree():
    rbd = pair(W([100.0, 2.0]), E([0.1]))
    with pytest.raises(_phase_type.NotSettled, match="agree to") as error:
        rbd.first_failure_sf(TIMES, rtol=1e-7)
    assert "first_failure_bounds" in str(error.value)
    assert "looser rtol" in str(error.value)


def test_a_long_run_start_is_refused_with_phases():
    rbd = pair(W([100.0, 2.0]), E([0.1]))
    with pytest.raises(NotImplementedError, match="stationary"):
        rbd.first_failure_sf(10.0, state="stationary")


def test_rtol_is_checked():
    rbd = pair(W([100.0, 2.0]), E([0.1]))
    for wrong in (0.0, 1.0, -1e-3, "1e-3", True):
        with pytest.raises(ValueError, match="rtol"):
            rbd.first_failure_sf(10.0, rtol=wrong)
        with pytest.raises(ValueError, match="rtol"):
            rbd.mean_time_to_first_failure(rtol=wrong)


def test_the_route_says_the_phases_are_numerical():
    route = pair(W([100.0, 2.0]), E([0.1])).analysis_routes()[
        "first_failure_sf"
    ]
    assert route.route == "numerical"
    assert "phases" in route.reason
    # Whether the values settle depends on the times and rtol asked, so
    # the route says that the call may refuse, and what to use instead.
    assert "NotSettled" in route.may_refuse
    assert "method='simulate'" in route.may_refuse
    assert "(may refuse)" in str(
        pair(W([100.0, 2.0]), E([0.1])).analysis_routes()
    )
    # A series structure's values are always given.
    series = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": W([100.0, 2.0]), "repairability": E([0.1])}},
    )
    assert series.analysis_routes()["first_failure_sf"].may_refuse == ""


# -- the phases themselves ----------------------------------------------------


def test_exponential_and_erlang_times_have_their_own_phases():
    grid = _phase_type.Grid(4)
    assert _phase_type.phases(E([0.2]), grid) == _phase_type.Phases(
        (0.2,), (1.0,)
    )
    assert _phase_type.phases(E([0.2]), grid, age=3.0).exact
    erlang = _phase_type.phases(G([3, 0.5]), grid)
    assert erlang.exact
    assert erlang.rates == (0.5,) * 3 and erlang.ends == (0.0, 0.0, 1.0)
    assert not _phase_type.phases(G([2.5, 0.5]), grid).exact


@pytest.mark.parametrize("life", [True, False])
@pytest.mark.parametrize(
    "model", [W([100.0, 2.0]), LN([math.log(50.0), 0.8]), G([2.5, 0.05])]
)
def test_the_phases_of_a_time_converge_to_it(model, life):
    # The phases' own distribution: the chain of one time, by hand.
    def survival(level, times):
        time = _phase_type.phases(model, _phase_type.Grid(level), life=life)
        count = len(time.rates)
        q = np.zeros((count, count))
        for k, (rate, ends) in enumerate(zip(time.rates, time.ends)):
            q[k, k] = -rate if k + 1 < count else -rate * ends
            if k + 1 < count:
                q[k, k + 1] = rate * (1.0 - ends)
        start = np.zeros(count)
        start[0] = 1.0
        # Its mean is the time's own, however coarse the grid.
        mean = start @ np.linalg.solve(-q, np.ones(count))
        assert mean == pytest.approx(float(model.mean()), rel=1e-6)
        return np.array([(start @ expm(q * t)).sum() for t in times])

    scale = _phase_type.scale(model)
    times = scale * np.array([0.5, 1.0, 2.0])
    exact = np.asarray(model.sf(times))
    errors = [
        np.max(np.abs(survival(level, times) - exact)) for level in (8, 16, 32)
    ]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.02


@pytest.mark.parametrize(
    "time, reference, error",
    [(1.0, 3.0420e-4, 1.6e-7), (5.0, 5.6463e-3, 2.6e-6)],
)
def test_a_voted_system_is_given_at_any_short_time(time, reference, error):
    # Three wearing units, two needed, in series with the vote's own. Its
    # chain is small enough at 2 and at 10, and so it is between: at 1 and
    # at 5 it was refused, as their grids were sized for ages far shorter
    # than asked (``_phase_type.BAND``). The references are simulations
    # written apart from the package (24 million histories each, of the
    # units alone, with the vote's own exact), and their standard errors.
    lives = {"a": 60.0, "b": 70.0, "c": 80.0, "v": 90.0}
    rbd = RepairableRBD(
        [("s", n) for n in "abc"] + [(n, "v") for n in "abc"] + [("v", "t")],
        {
            node: {"reliability": W([life, 1.8]), "repairability": E([0.3])}
            for node, life in lives.items()
        },
        k={"v": 2},
    )
    allowed = 4.0 * error + RTOL * reference
    assert abs(failing(rbd, time) - reference) <= allowed


def test_a_life_most_of_which_ends_at_once_beside_another():
    # A gamma of shape 0.12: a third have failed by an hour, of a mean life of
    # 1,200. The mean is by mpmath's quadrature of the pair's survival.
    never = surv.Exponential.from_params([1e-12])
    lives = {
        "a": surv.Gamma.from_params([0.12, 1e-4]),
        "b": surv.Exponential.from_params([2e-3]),
    }
    pair = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {
            name: {"reliability": life, "repairability": never}
            for name, life in lives.items()
        },
    )
    assert pair.mean_time_to_first_failure() == pytest.approx(
        1546.97939782, rel=1e-6
    )
