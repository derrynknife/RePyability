"""The first system failure where a share of the repairs takes no time
(``f0``): against chains written out by hand, the states of small plants
followed one by one, the same repairs with a very short one in place of none,
and the simulation."""

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import FunctionalDependency, NodeState, RepairableRBD
from repyability.tests.accuracy.tied import Need, Part, Plant

E = surv.Exponential.from_params
G = surv.Gamma.from_params

#: Units that fail once in 100 h, half of whose repairs take none; the
#: others 8 h on average.
FAILS, MENDS, NONE = 0.01, 0.125, 0.5
UNIT = {"reliability": E([FAILS]), "repairability": E([MENDS], f0=NONE)}
TIMES = np.array([5.0, 20.0, 100.0, 500.0])
RTOL = 1e-3


def beside(*units, **options):
    """Units any one of which is enough."""
    names = "abcd"[: len(units)]
    return RepairableRBD(
        [("s", n) for n in names] + [(n, "t") for n in names],
        dict(zip(names, units)),
        **options,
    )


def by_hand(moves, begin):
    """The chance of no failure by ``TIMES``, and the mean time to it, of the
    chain whose states' ``moves`` are ``{state: {after: rate}}``, "failed"
    the end of it, from the state ``begin``."""
    states = list(moves)
    rates = np.zeros((len(states),) * 2)
    for i, state in enumerate(states):
        for after, rate in moves[state].items():
            rates[i, i] -= rate
            if after != "failed":
                rates[i, states.index(after)] += rate
    at = states.index(begin)
    lasts = [expm(rates * t)[at].sum() for t in TIMES]
    return np.array(lasts), np.linalg.solve(-rates, np.ones(len(rates)))[at]


def agrees(rbd, lasts, mean, state=None):
    given = np.asarray(rbd.first_failure_sf(TIMES, state=state))
    lesser = np.minimum(lasts, 1.0 - lasts)
    assert np.all(np.abs(given - lasts) <= RTOL * lesser)
    found = rbd.mean_time_to_first_failure(state=state)
    assert found == pytest.approx(mean, rel=RTOL)


#: A pair, by how many are down. The system fails as the second does, though
#: that one be mended at once.
PAIR = {
    0: {1: 2 * FAILS * (1 - NONE)},
    1: {0: MENDS, "failed": FAILS},
}


def test_a_pair():
    lasts, mean = by_hand(PAIR, 0)
    assert mean == pytest.approx(1450.0)
    agrees(beside(UNIT, UNIT), lasts, mean)


@pytest.mark.parametrize(
    "state, up",
    [(NodeState(alive=False), 0.0), (NodeState(start_probability=0.7), 0.7)],
)
def test_a_pair_with_one_down_at_the_start(state, up):
    # It is down, so its repair is one of those that take some time.
    (new, all_new), (one, from_one) = by_hand(PAIR, 0), by_hand(PAIR, 1)
    agrees(
        beside(UNIT, UNIT),
        up * new + (1 - up) * one,
        up * all_new + (1 - up) * from_one,
        {"a": state},
    )


def test_a_job_done_at_once_lets_the_crew_go_on():
    # One crew: those that fail as it works wait, and as it goes on from one
    # each that takes no time leaves it to the next.
    p = NONE
    moves = {
        0: {1: 3 * FAILS * (1 - p)},
        1: {0: MENDS, 2: 2 * FAILS},
        2: {1: MENDS * (1 - p), 0: MENDS * p, "failed": FAILS},
    }
    lasts, mean = by_hand(moves, 0)
    agrees(beside(UNIT, UNIT, UNIT, repair_crews=1), lasts, mean)
    agrees(beside(UNIT, UNIT, repair_crews=1), *by_hand(PAIR, 0))


def test_a_priority_and_jobs_done_at_once():
    # ``a`` is taken first of those that wait, and its repairs take 20 h, all
    # of them; ``b``, ``c`` and ``d`` are alike. A state is what the crew is
    # at, whether ``a`` waits, and how many of the others do.
    slow, p = 0.05, NONE

    def next_job(first, others):
        """What the crew goes on to, with its chances."""
        if first:
            return {("a", 0, others): 1.0}
        out, chance = {}, 1.0
        for left in range(others - 1, -1, -1):
            out["x", 0, left] = chance * (1 - p)
            chance *= p
        out["none", 0, 0] = chance
        return out

    moves: dict = {
        ("none", 0, 0): {
            ("a", 0, 0): FAILS,
            ("x", 0, 0): 3 * FAILS * (1 - p),
        }
    }
    for at in "ax":
        for first in (0, 1) if at == "x" else (0,):
            for others in range(4 if at == "a" else 3):
                up_others = 3 - others - (at == "x")
                up_first = int(at != "a" and not first)
                if not up_others + up_first:
                    continue
                last = up_others + up_first == 1
                here: dict = {}
                if up_first:
                    after = "failed" if last else (at, 1, others)
                    here[after] = FAILS
                if up_others:
                    after = "failed" if last else (at, first, others + 1)
                    here[after] = here.get(after, 0.0) + up_others * FAILS
                rate = slow if at == "a" else MENDS
                for after, chance in next_job(first, others).items():
                    here[after] = here.get(after, 0.0) + rate * chance
                moves[at, first, others] = here
    first = {**UNIT, "repairability": E([slow]), "priority": 1}
    rbd = beside(first, UNIT, UNIT, UNIT, repair_crews=1)
    agrees(rbd, *by_hand(moves, ("none", 0, 0)))


@pytest.mark.parametrize("crews", [None, 1])
@pytest.mark.parametrize("effect", ["fails", "stops"])
def test_two_that_fail_together(effect, crews):
    # ``b`` fails with ``a`` (or stands still without it), each repair over
    # at once or not by itself: the plant's states, one by one.
    part = Part(FAILS, MENDS, at_once=NONE)
    edges = [("in", n) for n in "abc"] + [(n, "out") for n in "abc"]
    needs = [Need(("a",), ("b",), effect, 1)]
    plant = Plant(edges, dict.fromkeys("abc", part), needs, crews=crews)
    lasts = (
        plant.until_failure()
        .follow(TIMES.astype(int), 1.0)
        .probability(lambda state: state is not None)
    )
    options = {} if crews is None else {"repair_crews": crews}
    rbd = beside(
        *[UNIT] * 3,
        dependencies=[FunctionalDependency("a", ["b"], effect=effect)],
        **options,
    )
    agrees(rbd, lasts, plant.mean_until_failure())


@pytest.mark.parametrize("options", [{}, {"repair_crews": 1}])
def test_repairs_of_no_time_are_very_short_ones(options):
    life = surv.Weibull.from_params([120.0, 1.5])
    none = {"reliability": life, "repairability": G([2, 0.2], f0=0.3)}
    short = surv.MixtureModel.from_params(
        surv.Gamma, [[2.0, 0.2], [2.0, 2e5]], [0.7, 0.3]
    )
    other = {"reliability": life, "repairability": short}
    rbd, close = beside(none, none, **options), beside(other, other, **options)
    agrees(
        rbd,
        np.asarray(close.first_failure_sf(TIMES, rtol=1e-4)),
        close.mean_time_to_first_failure(rtol=1e-4),
    )


@pytest.mark.parametrize("down", [False, True])
def test_a_crew_s_delay_and_a_repair_against_the_simulation(down):
    # A failure is over at once only where neither takes any time. Down at
    # the start, a unit is in a repair that does, whatever the delay before.
    rbd = beside(UNIT, UNIT, repair_crews=2, crew_delay=E([0.2], f0=0.6))
    state = {"a": NodeState(alive=False)} if down else None
    times, runs = np.array([10.0, 60.0, 250.0]), 20_000
    lasts = np.asarray(rbd.first_failure_sf(times, state=state))
    seen = rbd.first_failure_sf(
        times,
        state=state,
        method="simulate",
        t_simulation=250.0,
        mc_samples=runs,
        seed=3,
    )
    error = np.sqrt(lasts * (1.0 - lasts) / runs)
    assert np.all(np.abs(np.asarray(seen) - lasts) <= 4.0 * error)
