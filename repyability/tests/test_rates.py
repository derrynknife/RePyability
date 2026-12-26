"""The rate at which a system's availability (or reliability) changes, split
among its components, and the Barlow-Proschan importance (#195).

With independent components the system is multilinear in them, so its rate
is the sum of each one's Birnbaum importance times its own rate: checked
against the system's own differences, closed forms, and jumps worked out
from the curves either side. The Barlow-Proschan importance is checked
against closed forms, against simulated lifetimes (which component's failure
ended each), and against the simulated failure criticality index."""

import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm

import repyability.rbd._block_replacement as block_replacement
from repyability import (
    BetaFactor,
    CCFGroup,
    FaultTree,
    Network,
    NodeState,
    NonRepairableRBD,
    RegressionNode,
    RepairableRBD,
)
from repyability.rbd import _barlow_proschan, _crews, _curves, _rates

E, W = surv.Exponential.from_params, surv.Weibull.from_params

BRIDGE = [
    ("s", "a"),
    ("s", "b"),
    ("a", "c"),
    ("b", "c"),
    ("a", "d"),
    ("c", "d"),
    ("b", "e"),
    ("c", "e"),
    ("d", "t"),
    ("e", "t"),
]
PAIR_THEN_C = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]


def lives():
    return {n: W([60 + 15 * i, 1.2 + 0.4 * i]) for i, n in enumerate("abcde")}


def changing(rbd, x, **held):
    """How fast a diagram's reliability changes, by a difference of it."""
    x = np.asarray(x, dtype=float)
    h = 1e-4 * x
    return (rbd.sf(x + h, **held) - rbd.sf(x - h, **held)) / (2.0 * h)


# -- a non-repairable diagram -------------------------------------------------


def test_the_parts_add_up_to_the_system_density():
    rbd = NonRepairableRBD(BRIDGE, lives())
    x = np.array([5.0, 40.0, 120.0])
    rate = rbd.reliability_rate(x)
    np.testing.assert_allclose(rate.rate, changing(rbd, x), rtol=1e-6)
    np.testing.assert_allclose(rate.rate, -rbd.df(x))
    np.testing.assert_allclose(sum(rate.node_rate.values()), rate.rate)
    assert rate.jump_times.size == 0


def test_a_node_s_part_is_the_system_moved_by_its_life_alone():
    # The system's change with one node's life moved on and the others
    # held: its part.
    rbd = NonRepairableRBD(BRIDGE, lives())
    t, h = 40.0, 1e-4
    rate = rbd.reliability_rate(t)
    at = {n: float(m.sf(t)) for n, m in rbd.reliabilities.items()}
    for node in "abcde":
        model = rbd.reliabilities[node]
        ends = []
        for moved in (t + h, t - h):
            given = {**at, node: float(model.sf(moved))}
            ends.append(float(np.ravel(rbd.system_probability(given))[0]))
        assert rate.node_rate[node] == pytest.approx(
            (ends[0] - ends[1]) / (2 * h), rel=1e-6
        )


def test_a_repeated_node_is_one_component():
    shared = NonRepairableRBD(
        [
            ("in", "a"),
            ("a", "psu"),
            ("psu", "out"),
            ("in", "b"),
            ("b", "psu2"),
            ("psu2", "out"),
        ],
        {"a": W([10, 2]), "b": W([12, 2]), "psu": W([20, 1.5]), "psu2": "psu"},
    )
    x = [2.0, 5.0]
    rate = shared.reliability_rate(x)
    assert set(rate.node_rate) == {"a", "b", "psu"}
    np.testing.assert_allclose(rate.rate, changing(shared, x), rtol=1e-6)


def test_a_common_cause_group_takes_its_part_together():
    rbd = NonRepairableRBD(
        PAIR_THEN_C,
        {"a": W([100, 2]), "b": W([100, 2]), "c": W([200, 1.5])},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    )
    rate = rbd.reliability_rate([20.0, 50.0])
    assert set(rate.node_rate) == {"c", ("a", "b")}
    change = changing(rbd, [20.0, 50.0])
    np.testing.assert_allclose(rate.rate, change, rtol=1e-6)
    shares = rbd.barlow_proschan_importance(50.0)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_held_nodes_take_no_part():
    rbd = NonRepairableRBD(BRIDGE, lives())
    rate = rbd.reliability_rate(40.0, working_nodes=["c"])
    assert rate.node_rate["c"] == 0.0
    assert rate.rate == pytest.approx(
        changing(rbd, 40.0, working_nodes=["c"]), rel=1e-6
    )
    assert rate.rate == -rbd.df(40.0, working_nodes=["c"])
    shares = rbd.barlow_proschan_importance(working_nodes=["c"])
    assert shares["c"] == 0.0
    assert sum(shares.values()) == pytest.approx(1.0)


def test_series_exponentials_share_by_their_rates():
    rates = {"a": 1.0, "b": 3.0, "c": 0.5}
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")],
        {n: E([r]) for n, r in rates.items()},
    )
    total = sum(rates.values())
    for x in (None, 0.3, [0.1, 2.0]):
        shares = rbd.barlow_proschan_importance(x)
        for node, rate in rates.items():
            np.testing.assert_allclose(shares[node], rate / total, rtol=1e-8)


def test_the_last_of_a_pair_to_fail_causes_its_failure():
    la, lb = 0.3, 0.1
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": E([la]), "b": E([lb])},
    )
    # Over the whole life, a fails last with probability lb / (la + lb).
    shares = rbd.barlow_proschan_importance()
    assert shares["a"] == pytest.approx(lb / (la + lb), rel=1e-8)
    # By x: P(b < a <= x) over P(both by x).
    x = 4.0
    a_last = (1 - np.exp(-la * x)) - la / (la + lb) * (
        1 - np.exp(-(la + lb) * x)
    )
    both = (1 - np.exp(-la * x)) * (1 - np.exp(-lb * x))
    assert rbd.barlow_proschan_importance(x)["a"] == pytest.approx(
        a_last / both, rel=1e-7
    )


def test_barlow_proschan_against_simulated_lifetimes():
    rbd = NonRepairableRBD(
        PAIR_THEN_C, {"a": W([100, 2]), "b": W([100, 2]), "c": W([200, 1.5])}
    )
    rng = np.random.default_rng(7)
    n = 200_000
    a = 100 * rng.weibull(2.0, n)
    b = 100 * rng.weibull(2.0, n)
    c = 200 * rng.weibull(1.5, n)
    pumps = np.maximum(a, b)
    system = np.minimum(pumps, c)
    caused = {"c": c < pumps, "a": (c >= pumps) & (a > b)}
    caused["b"] = ~caused["c"] & ~caused["a"]
    for x in (None, 50.0):
        within = np.ones(n, bool) if x is None else system <= x
        shares = rbd.barlow_proschan_importance(x)
        for node, flags in caused.items():
            p = flags[within].mean()
            sd = np.sqrt(p * (1 - p) / within.sum())
            assert abs(shares[node] - p) < 4 * sd, (x, node)


def series_with(life, rate):
    """A part of ``life`` and one that fails at ``rate``, either of which
    fails the system: a diagram, a fault tree and a network."""
    other = E([rate])
    return (
        NonRepairableRBD(
            [("s", "a"), ("a", "b"), ("b", "t")], {"a": life, "b": other}
        ),
        FaultTree({"top": ("or", ["a", "b"])}, {"a": life, "b": other}),
        Network({"a": ("s", "m", life), "b": ("m", "t", other)}, "s", "t"),
    )


@pytest.mark.parametrize("offset", [None, 1.0, 1000.0])
@pytest.mark.parametrize("shape", [1 / 9, 0.4, 0.5, 0.9])
def test_barlow_proschan_of_a_density_infinite_where_it_starts(shape, offset):
    # A gamma life T of shape under 1 fails first with probability
    # E[exp(-r T)], r the other part's rate. Of a ninth, a spread of 3, 1.4%
    # of the units fail before the next time a float can hold after 1000.
    rate, r = shape * 1e-3, 1e-3
    life = surv.Gamma.from_params([shape, rate], gamma=offset)
    right = (rate / (rate + r)) ** shape * np.exp(-r * (offset or 0.0))
    for system in series_with(life, r):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            shares = system.barlow_proschan_importance()
        assert shares["a"] == pytest.approx(right, rel=2e-9)
        assert shares["b"] == pytest.approx(1 - right, rel=2e-9)


@pytest.mark.parametrize(
    "shape, right", [(0.9, 0.5244093444612117), (0.7, 0.577076364995802)]
)
def test_barlow_proschan_by_a_time_of_a_density_infinite_at_0(shape, right):
    # The Weibull's part over the sum by 500, both parts' integrals by mpmath
    # at 30 digits.
    for system in series_with(W([1000.0, shape]), 1e-3):
        shares = system.barlow_proschan_importance(500.0)
        assert shares["a"] == pytest.approx(right, rel=1e-9)
        assert shares["b"] == pytest.approx(1 - right, rel=1e-9)


def test_barlow_proschan_of_a_life_that_ends_at_a_fixed_time():
    # It brings the system down if the other part lasts to 30.
    right = np.exp(-0.02 * 30.0)
    for system in series_with(surv.ExactEventTime.from_params(30.0), 0.02):
        shares = system.barlow_proschan_importance()
        assert shares["a"] == pytest.approx(right, rel=1e-12)
        assert shares["b"] == pytest.approx(1 - right, rel=1e-12)
        by = system.barlow_proschan_importance([29.9, 30.0])
        np.testing.assert_allclose(by["a"], [0.0, right], rtol=1e-12)


def test_parts_that_fail_at_one_and_the_same_time_share_what_they_do():
    names = "abc"
    rbd = NonRepairableRBD(
        [("s", n) for n in names]
        + [(n, "v") for n in names]
        + [("v", "x"), ("x", "t")],
        {**{n: surv.ExactEventTime.from_params(30.0) for n in names}}
        | {"v": E([0.01]), "x": E([0.02])},
        k={"v": 2},
    )
    shares = rbd.barlow_proschan_importance()
    last = np.exp(-0.03 * 30.0)
    for n in names:
        assert shares[n] == pytest.approx(last / 3, rel=1e-9)
    assert shares["v"] == pytest.approx((1 - last) / 3, rel=1e-9)
    assert shares["x"] == pytest.approx((1 - last) * 2 / 3, rel=1e-9)


@pytest.mark.parametrize("n", [10, 1000])
def test_barlow_proschan_of_failures_at_the_times_in_the_data(n):
    # A Kaplan-Meier fit fails 1/n of the units at each of n times; the
    # other part fails at the rate r in between.
    times, r = np.arange(1.0, n + 1.0), 2.0 / n
    first = np.exp(-r * times).sum() / n
    before = np.exp(-r * np.append(0.0, times))
    other = np.sum((1.0 - np.arange(n) / n) * (before[:-1] - before[1:]))
    right = first / (first + other)
    life = surv.KaplanMeier.fit(times)
    _, tree, network = series_with(E([1.0]), r)
    tree = FaultTree(tree.gates, {**tree.events, "a": life})
    network = Network(
        {"a": ("s", "m", life), "b": ("m", "t", E([r]))}, "s", "t"
    )
    for system in (tree, network):
        shares = system.barlow_proschan_importance()
        assert shares["a"] == pytest.approx(right, rel=1e-12)
    # Two of them, the second's failures half a step after the first's, and
    # both needed: the one to fail last brings it about.
    late = surv.KaplanMeier.fit(times + 0.5)
    both = FaultTree({"top": ("and", ["a", "b"])}, {"a": life, "b": late})
    shares = both.barlow_proschan_importance()
    assert shares["a"] == pytest.approx((n - 1) / (2 * n), rel=1e-12)


def test_units_dead_on_arrival_have_no_part():
    # Two in parallel, a share of each dead at 0: a brings the system down
    # if it is alive at 0 and fails after b, which may be dead at 0.
    dead, rates = {"a": 0.3, "b": 0.05}, {"a": 0.3, "b": 0.1}
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {n: E([rates[n]], f0=dead[n]) for n in "ab"},
    )
    parts = {
        n: (1 - dead[n]) * (1 - (1 - dead[m]) * rates[n] / sum(rates.values()))
        for n, m in ("ab", "ba")
    }
    shares = rbd.barlow_proschan_importance()
    for n, part in parts.items():
        assert shares[n] == pytest.approx(part / sum(parts.values()), rel=1e-9)
    # Held, a node brings nothing down.
    assert rbd.barlow_proschan_importance(broken_nodes=["b"]) == {
        "a": 1.0,
        "b": 0.0,
    }
    held = rbd.barlow_proschan_importance(working_nodes=["b"])
    assert all(np.isnan(share) for share in held.values())


@pytest.mark.parametrize("offset", [0.0, 1000.0])
def test_barlow_proschan_of_a_common_cause_group_at_an_offset(offset):
    # Two exponential units beside each other, a tenth of their failure rate
    # shared, then an exponential valve, all from the offset: the pair works
    # with probability 2 exp(-1.9 r t) - exp(-2.8 r t).
    r, v = 0.01, 0.004
    unit = E([r], gamma=offset) if offset else E([r])
    valve = E([v], gamma=offset) if offset else E([v])
    rbd = NonRepairableRBD(
        PAIR_THEN_C,
        {"a": unit, "b": unit, "c": valve},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    )
    c = 0.1 * r
    right = 2 * v / (v + c + 0.9 * r) - v / (v + c + 1.8 * r)
    shares = rbd.barlow_proschan_importance()
    assert shares["c"] == pytest.approx(right, rel=1e-9)
    assert shares["a", "b"] == pytest.approx(1 - right, rel=1e-9)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_barlow_proschan_early_in_life_asked_with_late(unit):
    # Two in parallel whose chances of failing grow as t^12 and t^6: early on
    # (1e-36 and 1e-18 here) the first fails last 12 times in 18. Asked for
    # with the whole life's, the early shares are as close.
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": W([100.0 * unit, 12.0]), "b": W([100.0 * unit, 6.0])},
    )
    shares = rbd.barlow_proschan_importance([0.1 * unit, 1000.0 * unit])
    np.testing.assert_allclose(shares["a"][0], 2 / 3, rtol=1e-10)
    np.testing.assert_allclose(shares["b"][0], 1 / 3, rtol=1e-10)
    alone = rbd.barlow_proschan_importance()
    assert shares["a"][1] == pytest.approx(alone["a"], rel=1e-9)


def test_barlow_proschan_of_lives_whose_load_changes():
    # Exponential lives in series, a's load going down and b's up at 1. No
    # quantiles of theirs are known: the integral has the time 1 alone, and
    # goes on until both have failed.
    rng = np.random.default_rng(7)
    load = np.repeat([1.0, 2.0], 40)
    lifetimes = 100.0 * rng.weibull(1.5, load.size) / load**2
    model = surv.ExponentialPH.fit(lifetimes, Z=load[:, None])
    low, high = (
        float(model.Hf(np.ones(1), np.array([[at]]))[0]) for at in (1.0, 2.0)
    )

    def under(first, then):
        changes = surv.StepSchedule.from_changepoints(
            [0.0, 1.0], [[first], [then]]
        )
        return RegressionNode(model, schedule=changes)

    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": under(2.0, 1.0), "b": under(1.0, 2.0)},
    )
    left = np.exp(-(low + high))
    right = (high * (1.0 - left) + low * left) / (low + high)
    shares = rbd.barlow_proschan_importance()
    assert shares["a"] == pytest.approx(right, rel=1e-9)
    assert shares["b"] == pytest.approx(1.0 - right, rel=1e-9)


def test_lives_of_a_user_s_own_that_go_in_steps():
    # Each part fails at one of ten times, as likely at each, and its
    # reliability alone says so. At the same ten times the two share alike.
    # With the second's each the next number after the first's, the first
    # fails first 55 times in 100: at an earlier time of the ten, or at the
    # same one.
    class Steps:
        def __init__(self, times):
            self.times = np.sort(times)

        def sf(self, x):
            failed = np.searchsorted(self.times, x, side="right")
            return 1.0 - failed / len(self.times)

    def shares(first, second):
        rbd = NonRepairableRBD(
            [("s", "a"), ("a", "b"), ("b", "t")],
            {"a": Steps(first), "b": Steps(second)},
        )
        return rbd.barlow_proschan_importance()["a"]

    times = np.random.default_rng(3).uniform(1.0, 100.0, 10)
    assert shares(times, times) == pytest.approx(0.5, rel=1e-9)
    later = np.nextafter(times, np.inf)
    assert shares(times, later) == pytest.approx(0.55, rel=1e-9)


def test_barlow_proschan_says_where_it_falls_short(monkeypatch):
    monkeypatch.setattr(_barlow_proschan, "MOST", 8)
    rbd = NonRepairableRBD(BRIDGE, lives())
    with pytest.warns(RuntimeWarning, match="target accuracy") as caught:
        rbd.barlow_proschan_importance()
    assert caught[0].filename == __file__


def test_shapes_and_a_system_that_has_not_failed():
    rbd = NonRepairableRBD(BRIDGE, lives())
    shares = rbd.barlow_proschan_importance([[0.0, 10.0], [50.0, 100.0]])
    assert shares["a"].shape == (2, 2)
    assert np.isnan(shares["a"][0, 0])
    np.testing.assert_allclose(
        sum(v[~np.isnan(v)] for v in shares.values()), 1.0
    )
    with pytest.raises(ValueError, match="non-negative"):
        rbd.barlow_proschan_importance(-1.0)


# -- a repairable diagram ----------------------------------------------------


def unit(life, repair=None, **more):
    return {
        "reliability": life,
        "repairability": E([1.0]) if repair is None else repair,
        **more,
    }


def one_node(component):
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": component})


def exponential_series(rates):
    nodes = list(rates)
    edges = [("s", nodes[0])]
    edges += list(zip(nodes, nodes[1:]))
    edges += [(nodes[-1], "t")]
    return RepairableRBD(edges, {n: unit(E([r])) for n, r in rates.items()})


def test_a_series_of_exponential_units_in_closed_form():
    rates = {"a": 0.1, "b": 0.3}
    rbd = exponential_series(rates)
    x = np.array([0.0, 0.5, 2.0, 7.0])

    def available(lam):
        return 1 / (1 + lam) + lam / (1 + lam) * np.exp(-(1 + lam) * x)

    def changing(lam):
        return -lam * np.exp(-(1 + lam) * x)

    rate = rbd.availability_rate(x)
    a, b = available(0.1), available(0.3)
    expected = {"a": b * changing(0.1), "b": a * changing(0.3)}
    for node, value in expected.items():
        np.testing.assert_allclose(rate.node_rate[node], value, atol=4e-6)
    np.testing.assert_allclose(rate.rate, sum(expected.values()), atol=4e-6)
    assert rate.jump_times.size == 0


def own_rate(rbd, x, h=0.024, **given):
    """The system's own rate: central differences of its point availability
    a step of its coarsest curve's grid either side (each curve is linear
    between its points), or ``h`` for a chain's exact curve."""
    return (
        rbd.point_availability(np.asarray(x) + h, **given)
        - rbd.point_availability(np.asarray(x) - h, **given)
    ) / (2 * h)


def mixed():
    return RepairableRBD(
        PAIR_THEN_C,
        {
            "a": unit(W([10, 2.5])),
            "b": unit(E([0.1])),
            "c": unit(W([30, 1.5]), E([0.5])),
        },
    )


def test_the_parts_add_up_to_the_system_s_rate():
    rbd = mixed()
    x = np.array([0.7, 2.0, 4.5, 9.9, 15.0])
    rate = rbd.availability_rate(x)
    np.testing.assert_allclose(rate.rate, own_rate(rbd, x), rtol=2e-4)
    np.testing.assert_allclose(sum(rate.node_rate.values()), rate.rate)


def test_jumps_at_block_replacements_that_take_time():
    # Both a and c come off line at each block time, together.
    rbd = RepairableRBD(
        PAIR_THEN_C,
        {
            "a": unit(
                W([10, 2.5]),
                preventive={
                    "policy": "block",
                    "interval": 5.0,
                    "duration": E([4.0]),
                },
            ),
            "b": unit(E([0.1])),
            "c": unit(
                W([30, 1.5]),
                E([0.5]),
                preventive={
                    "policy": "block",
                    "interval": 5.0,
                    "duration": E([2.0]),
                },
            ),
        },
    )
    rate = rbd.availability_rate([3.0, 12.0])
    np.testing.assert_allclose(rate.jump_times, [5.0, 10.0])
    before = rbd.point_availability(rate.jump_times * (1.0 - 1e-11))
    after = rbd.point_availability(rate.jump_times)
    np.testing.assert_allclose(rate.jumps, after - before, atol=1e-9)
    np.testing.assert_allclose(sum(rate.node_jumps.values()), rate.jumps)
    assert np.all(rate.node_jumps["b"] == 0.0)
    # Both a and c take part in each jump.
    assert np.all(rate.node_jumps["a"] < 0) and np.all(
        rate.node_jumps["c"] < 0
    )


def fixed(length):
    return surv.ExactEventTime.from_params([length])


@pytest.mark.parametrize(
    "every, takes", [(85.5, 21.19), (100.0, 20.0), (0.3, 0.1), (1234.5, 7.7)]
)
def test_the_units_replaced_together_come_back_in_a_jump(every, takes):
    # Those up as a replacement falls due go down together, and all come
    # back once its fixed time is over: the same jump, up. An end worked out
    # as a start plus a length can be a rounding off the instant at which
    # the curve turns, and was then left out.
    rbd = one_node(
        unit(
            W([3.0 * every, 2.0]),
            E([5.0 / every]),
            preventive={
                "policy": "block",
                "interval": every,
                "duration": fixed(takes),
            },
        )
    )
    rate = rbd.availability_rate(1.9 * every)
    np.testing.assert_allclose(rate.jump_times, [every, every + takes])
    up = rbd.point_availability(every * (1.0 - 1e-12))
    np.testing.assert_allclose(rate.jumps, [-up, up], rtol=1e-9)
    # At the end, the rate is the one from then on: no part of the jump.
    at, later = rbd.availability_rate(
        [rate.jump_times[1], rate.jump_times[1] + 1e-6 * every]
    ).rate
    assert at == pytest.approx(later, rel=1e-4)


#: Each way to replace a unit, and when units go down together to 390 h.
REPLACED = {
    "never": (None, []),
    "in blocks": ({"policy": "block", "interval": 100.0}, [100, 200, 300]),
    "at an age": ({"policy": "age", "interval": 100.0}, [100]),
    "on condition": (
        {"policy": "condition", "interval": 50.0, "threshold": 0.12},
        [100, 150, 200, 250, 300, 350],
    ),
    "at given times": ({"replace_at": [80.0, 230.0]}, [80, 230]),
}


@pytest.mark.parametrize("takes", [None, 20.0, "varies"])
@pytest.mark.parametrize("how", REPLACED)
def test_the_end_of_a_finer_grid_is_no_place_of_its_own(how, takes):
    # The curve of units put in together is worked out on ever finer grids
    # from then on, each up to its own end (for those back at 120 h, 25 h
    # later at 145 h). Nothing happens at one: two readings of one curve, a
    # hair apart, are no jump, and the rate is that at which the values go on
    # (that of those back at 120 h was +1.7e-4 at 145 h, for -1.4e-4).
    policy, down = REPLACED[how]
    component = unit(W([300.0, 2.0]), E([0.05]))
    if policy is not None:
        lasts = {None: None, "varies": E([0.2])}
        duration = lasts[takes] if takes in lasts else fixed(takes)
        component["preventive"] = {**policy, "duration": duration}
    rbd = one_node(component)
    expected = np.array(down if takes else [], dtype=float)
    if takes == 20.0:
        # Replaced at an age, those back from it are all of one age.
        later = [120.0, 220.0, 240.0, 340.0, 360.0]
        more = later if how == "at an age" else expected + takes
        expected = np.sort(np.append(expected, more))
    np.testing.assert_allclose(
        rbd.availability_rate(390.0).jump_times, expected
    )
    curve = _curves._availability_curves(rbd, 400.0, set())["a"]
    at = np.unique(_rates.curve_breaks(curve, 0.0, 390.0))
    apart = np.abs(np.subtract.outer(at, np.append(expected, 0.0)))
    at = at[apart.min(axis=1) > 1e-6]
    after = at + 1e-9 + np.multiply.outer([0.0, 1e-4, 2e-4], np.ones(len(at)))
    up = rbd.point_availability(after.ravel()).reshape(after.shape)
    going_on = np.array([-3.0, 4.0, -1.0]) @ up / 2e-4
    np.testing.assert_allclose(
        rbd.availability_rate(at).rate, going_on, rtol=1e-3, atol=1e-5
    )


def test_a_unit_that_does_not_jump_as_another_does():
    # One of the grids of "a" ends at 125 h, as the units of "b" are back.
    policy = {"policy": "block", "interval": 100.0}
    together = {
        "a": unit(W([300.0, 2.0]), E([0.05]), preventive=policy),
        "b": unit(
            W([300.0, 2.0]),
            E([0.05]),
            preventive={**policy, "duration": fixed(25.0)},
        ),
    }
    pair = RepairableRBD([("s", "a"), ("a", "b"), ("b", "t")], together)
    rate = pair.availability_rate(190.0)
    np.testing.assert_allclose(rate.jump_times, [100.0, 125.0])
    assert np.all(rate.node_jumps["a"] == 0.0)
    nested = RepairableRBD([("s", "n"), ("n", "t")], {"n": pair})
    inside = nested.availability_rate(190.0)
    np.testing.assert_allclose(inside.jump_times, [100.0, 125.0])
    np.testing.assert_allclose(inside.jumps, rate.jumps, rtol=1e-9)


def test_the_rate_as_the_second_maintenance_falls_due():
    # A unit that fails at a constant rate, is repaired in no time and is
    # maintained at an age, for a time that varies: by the second time that
    # falls due it is down for a first one with probability ``down``, and
    # from then on units go down that were put in after a first maintenance,
    # or a failure, an age before. A closed form.
    fails, back, age = 1.0 / 300.0, 0.2, 100.0
    rbd = one_node(
        {
            "reliability": E([fails]),
            "repairability": None,
            "preventive": {"interval": age, "duration": E([back])},
        }
    )
    reach = np.exp(-fails * age)
    share = fails / back
    down = reach * (share + (1.0 - share) * np.exp(-back * age))
    put_in = fails * (1.0 - reach) + back * reach
    assert rbd.availability_rate(2.0 * age).rate == pytest.approx(
        back * down - reach * put_in, rel=1e-5
    )


@pytest.mark.parametrize(
    "every, test, repair", [(85.5, 21.19, 9.489), (54.0, 3.3, 18.1)]
)
def test_a_test_s_ends_are_jumps(every, test, repair):
    # Off line at the test, a unit is back at its end if it worked, and if
    # it had failed, once repaired after it: closed forms.
    rate = 0.4 / every
    rbd = one_node(
        unit(
            E([rate]),
            fixed(repair),
            inspection={"interval": every, "duration": fixed(test)},
        )
    )
    out = rbd.availability_rate(1.9 * every)
    np.testing.assert_allclose(
        out.jump_times, [every, every + test, every + test + repair]
    )
    up = np.exp(-rate * every)
    np.testing.assert_allclose(out.jumps, [-up, up, 1.0 - up], rtol=1e-9)


@pytest.mark.parametrize(
    "takes, gone", [(10.0, 3.0), (21.19, 6.3), (2001.3, 2000.7)]
)
@pytest.mark.parametrize("maintenance", [False, True])
def test_the_end_of_a_down_time_under_way_is_a_jump(takes, gone, maintenance):
    # (2,000.7 h into 2,001.3: the end is 0.6 h on, a time the clock reads
    # far more finely than it does the whole.)
    component = unit(
        W([5000.0, 2.0]),
        fixed(takes),
        preventive={"interval": 6000.0, "duration": fixed(takes)},
    )
    state = {
        "a": NodeState(alive=False, maintenance=maintenance, down_for=gone)
    }
    out = one_node(component).availability_rate(
        2.0 * (takes - gone), state=state
    )
    np.testing.assert_allclose(out.jump_times, [takes - gone])
    np.testing.assert_allclose(out.jumps, [1.0], rtol=1e-9)


@pytest.mark.parametrize("life", [E([1 / 50_000]), W([40_000, 2.5])])
def test_a_tested_unit_comes_back_at_its_repair_s_density(life):
    # Tested once a year for 2 hours and mended when it is found failed. A
    # day after a test the grid's own step is hours long, and what comes
    # back then has a density of its own: found failed with probability
    # ``failed``, back ``u`` after the test is over at the repair's density
    # and then a new unit's failures; the rest a year old when it is over.
    every, takes = 8_760.0, 2.0
    repair = surv.LogNormal.from_params([np.log(8), 0.6])
    tested = {"interval": every, "duration": fixed(takes)}
    rbd = one_node(unit(life, repair, inspection=tested))
    failed = float(life.ff(every))
    after = np.array([0.5, 2.0, 8.0, 24.0, 72.0])

    def failing(t, density):
        """Of the units back at ``density``, those failing at ``t``."""
        return quad(
            lambda u: float(density(u) * life.df(t - u)),
            0.0,
            t,
            points=[p * t for p in (0.05, 0.2, 0.5, 0.8, 0.95)],
            epsrel=1e-10,
        )[0]

    back = [float(repair.df(u)) - failing(u, repair.df) for u in after]
    right = failed * np.array(back) - life.df(every + after)
    rate = rbd.availability_rate(every + takes + after).rate
    np.testing.assert_allclose(rate, right, rtol=1e-6)

    # And in a repair that had gone on for 3 hours at 0.
    def left(u):
        return repair.df(3.0 + u) / float(repair.sf(3.0))

    right = [float(left(u)) - failing(u, left) for u in after]
    start = {"a": NodeState(alive=False, down_for=3.0)}
    rate = rbd.availability_rate(after, state=start).rate
    np.testing.assert_allclose(rate, right, rtol=1e-6)


def test_a_tested_unit_comes_back_from_a_test_of_any_length():
    # Exponential times: a chain from the test on. Its states: up in the
    # test, failed in the test, up, failed, and in its repair.
    fails, over, mended = 1 / 50_000, 1 / 2, 1 / 8
    inspected = {"interval": 8_760.0, "duration": E([over])}
    rbd = one_node(unit(E([fails]), E([mended]), inspection=inspected))
    rates = np.zeros((5, 5))
    rates[0, 2] = rates[1, 4] = over
    rates[2, 3], rates[4, 2] = fails, mended
    rates -= np.diag(rates.sum(axis=1))
    up = np.exp(-fails * 8_760)
    after = np.array([0.0, 0.5, 2.0, 8.0, 24.0, 48.0, 96.0])
    right = [
        ([up, 1 - up, 0, 0, 0] @ expm(rates * s) @ rates)[2] for s in after
    ]
    rate = rbd.availability_rate(8_760.0 + after)
    # (To the two times' total, which is read from a table.)
    np.testing.assert_allclose(rate.rate, right, rtol=5e-5)
    np.testing.assert_allclose(rate.node_rate["a"], right, rtol=5e-5)


def maintained_briefly(policy):
    """A unit maintained every 80 days for about 6 hours: far shorter than
    its curve's grid step (#240)."""
    return RepairableRBD(
        [("s", "v"), ("v", "t")],
        {
            "v": unit(
                W([160.0, 1.5]),
                E([2.0]),
                preventive={
                    "policy": policy,
                    "interval": 80.0,
                    "duration": E([4.0]),
                },
            )
        },
    )


@pytest.mark.parametrize("policy", ["age", "block"])
def test_a_maintenance_shorter_than_a_step_is_differentiated_exactly(
    policy, monkeypatch
):
    # Just after the first maintenance, and the second: the unit's rate is
    # its recovery from it, as fast as the maintenance is short. The whole
    # curve differenced over its grid's step smoothed the recovery over (a
    # percent off, #240); its dips are differentiated on their own scale.
    # (On a grid as coarse as that, for a unit put in at a date too.)
    monkeypatch.setattr(_curves, "_BETWEEN_DATES_STEPS", 1_000)
    rbd = maintained_briefly(policy)
    x = np.array([80.3, 81.0, 82.0, 160.6])
    rate = rbd.availability_rate(x).rate
    curve = _curves._availability_curves(rbd, 200.0, set())["v"]
    smoothed = _rates.differences(curve, x, 200.0)
    assert np.max(np.abs(smoothed / rate - 1.0)) > 0.005
    monkeypatch.setattr(_curves, "_POINT_STEPS", 16_000)
    monkeypatch.setattr(_curves, "_BETWEEN_DATES_STEPS", 16_000)
    monkeypatch.setattr(block_replacement, "_MIN_STEPS", 32_000)
    monkeypatch.setattr(block_replacement, "_MAX_STEPS", 64_000)
    finer = rbd.availability_rate(x).rate
    np.testing.assert_allclose(rate, finer, rtol=3e-4)


def test_a_difference_keeps_to_its_own_side_of_a_jump():
    """Among breaks that crowd together just after a jump, far closer than a
    step, and just before the next."""

    class Jumps:
        """It falls at a half, and jumps up to 1 at 100 and at 200."""

        near = 1e-12 * 4.0 ** np.arange(8)

        def at(self, x):
            return 1.0 - 0.005 * (np.asarray(x) % 100.0)

        def breaks(self, start, stop):
            every = np.array([100.0, 200.0])
            each = np.concatenate([every, 100 + self.near, 200 - self.near])
            each = np.sort(each)
            return each[(each >= start) & (each <= stop)]

        def may_jump(self, start, stop):
            return np.array([t for t in (100.0, 200.0) if start <= t <= stop])

    since = 1e-12 * 2.0 ** np.arange(1.0, 16.0)
    x = np.sort(np.concatenate([100.0 + since, 200.0 - since]))
    rate = _rates.differences(Jumps(), x, 200.0)
    np.testing.assert_allclose(rate, -0.005, 1e-3)


def test_a_nested_rbd_s_rate_is_its_nodes_by_their_importance():
    # Its own nodes' rates (exact for their dips) times their importance,
    # not its curve differenced as a whole.
    inner = maintained_briefly("age")
    outer = RepairableRBD(
        PAIR_THEN_C,
        {"a": inner, "b": unit(E([0.1])), "c": unit(W([30, 1.5]))},
    )
    x = np.array([80.3, 81.0, 160.6])
    nested = _curves._availability_curves(outer, 200.0, set())["a"]
    own = _curves._availability_curves(inner, 200.0, set())["v"]
    exact = _rates.derivative(own, x, 200.0)
    np.testing.assert_allclose(
        _rates.derivative(nested, x, 200.0), exact, rtol=1e-12
    )
    smoothed = _rates.differences(nested, x, 200.0)
    assert np.max(np.abs(smoothed / exact - 1.0)) > 0.005
    rate = outer.availability_rate(x)
    np.testing.assert_allclose(sum(rate.node_rate.values()), rate.rate)


def test_the_rates_and_jumps_make_up_the_change():
    # Integrated, the rate and the jumps give the change in availability.
    rbd = RepairableRBD(
        PAIR_THEN_C,
        {
            "a": unit(
                W([10, 2.5]),
                preventive={
                    "policy": "age",
                    "interval": 5.0,
                    "duration": E([4.0]),
                },
            ),
            "b": unit(E([0.1])),
            "c": unit(W([30, 1.5])),
        },
    )
    # (Up to 9: from 10, a unit's second replacement on age comes in a
    # burst, which the curve follows more coarsely than its rate needs.)
    end = 9.0
    jumps = rbd.availability_rate(end)
    assert jumps.jump_times.size >= 1
    # The rate between the jumps (just short of each, before it), by the
    # trapezoidal rule, and the jumps themselves.
    edges = np.concatenate([[0.0], jumps.jump_times, [end]])
    integral = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.linspace(lo, hi, 4001)
        if hi < end:
            x[-1] = hi * (1.0 - 1e-11)
        rate = rbd.availability_rate(x).rate
        integral += np.sum(0.5 * (rate[1:] + rate[:-1]) * np.diff(x))
    change = rbd.point_availability(end) - rbd.point_availability(0.0)
    assert integral + jumps.jumps.sum() == pytest.approx(change, abs=2e-6)


def test_from_a_state_a_component_in_repair_pulls_the_system_up():
    rbd = mixed()
    down = {"c": NodeState(alive=False)}
    rate = rbd.availability_rate(0.5, state=down)
    assert rate.node_rate["c"] > 0.0
    assert rate.rate == pytest.approx(
        float(own_rate(rbd, 0.5, state=down)), rel=3e-5
    )


def test_held_components_take_no_part():
    rbd = mixed()
    rate = rbd.availability_rate([1.0, 5.0], broken_nodes=["b"])
    np.testing.assert_array_equal(rate.node_rate["b"], 0.0)
    # (At 1.0 the curves are on their early grids, of a step of 0.0012:
    # differences 0.024 either side are 3.1e-5 from the rate there, and
    # 3.5e-6 at 0.003.)
    np.testing.assert_allclose(
        rate.rate,
        own_rate(rbd, [1.0, 5.0], h=0.003, broken_nodes=["b"]),
        rtol=3e-5,
    )


# -- repair crews and common-cause groups (#199) ------------------------------


def test_with_one_crew_each_part_is_its_own_transitions():
    # a and b in parallel, one crew between them: a's failure takes the
    # system down only while b is under repair, and the end of a's repair
    # brings it back while b waits (the crew then takes b's). So a's part
    # is -l_a P(b in repair alone) + m_a P(a in repair, b waiting).
    from scipy.linalg import expm

    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit(E([0.3]), E([1.0])), "b": unit(E([0.2]), E([0.5]))},
        repair_crews=1,
    )
    x = np.array([0.0, 0.4, 2.0, 30.0])
    rate = rbd.availability_rate(x)
    chain = _crews._crew_chain(rbd)
    generator = chain.generator.toarray()
    a, b = (chain.nodes.index(n) for n in "ab")
    state = {s: k for k, s in enumerate(chain.states)}
    rates = {"a": (0.3, 1.0), "b": (0.2, 0.5)}
    for t, got_a, got_b in zip(x, rate.node_rate["a"], rate.node_rate["b"]):
        p = expm(generator * t)[0]
        for node, me, other, got in (("a", a, b, got_a), ("b", b, a, got_b)):
            fails, repairs = rates[node]
            expected = (
                -fails * p[state[((other,), ())]]
                + repairs * p[state[((me,), (other,))]]
            )
            assert got == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(
        rate.rate[1:], own_rate(rbd, x[1:], h=1e-6), atol=1e-9
    )


def test_crews_around_a_nested_rbd():
    # The nested RBD has a crew of its own: its part is its importance over
    # the crews' chain times its own rate.
    inner = RepairableRBD(
        [("s", "p"), ("p", "t")], {"p": unit(W([8, 2.0]), E([2.0]))}
    )
    rbd = RepairableRBD(
        PAIR_THEN_C,
        {"a": unit(E([0.3])), "b": unit(E([0.2]), E([0.5])), "c": inner},
        repair_crews=1,
    )
    x = np.array([1.0, 3.0, 9.0])
    rate = rbd.availability_rate(x)
    np.testing.assert_allclose(rate.rate, own_rate(rbd, x), rtol=2e-4)
    assert np.all(rate.node_rate["c"] < 0.0)


def test_a_common_cause_group_s_shared_causes_are_the_group_s_part():
    # Two members in parallel, all up at 0: only the shared cause, which
    # fails both, takes the system down then.
    beta, rate_ = 0.2, 0.1
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {n: unit(E([rate_])) for n in "ab"},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(beta))],
    )
    at0 = rbd.availability_rate(0.0)
    assert at0.node_rate[("a", "b")] == pytest.approx(-beta * rate_, rel=1e-12)
    assert at0.node_rate["a"] == pytest.approx(0.0, abs=1e-15)
    x = np.array([0.5, 4.0, 40.0])
    rate = rbd.availability_rate(x)
    np.testing.assert_allclose(rate.rate, own_rate(rbd, x, h=1e-6), atol=1e-10)
    assert set(rate.node_rate) == {"a", "b", ("a", "b")}


def test_a_hidden_group_s_tests_split_its_jumps():
    # Tested every 10, staggered: each test's jump is its member's; tested
    # together, they share each jump alike. Either way the jumps are the
    # system's, and with the rates they make up its change.
    def tested(offsets):
        spec = {
            n: {
                "reliability": E([0.01]),
                "repairability": "instant",
                "inspection": {"interval": 10.0, "offset": offset},
            }
            for n, offset in zip("ab", offsets)
        }
        spec["c"] = unit(E([0.002]))
        return RepairableRBD(
            PAIR_THEN_C,
            spec,
            ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.2))],
        )

    staggered = tested([0.0, 5.0])
    rate = staggered.availability_rate(23.0)
    np.testing.assert_allclose(rate.jump_times, [5.0, 10.0, 15.0, 20.0])
    before = staggered.point_availability(rate.jump_times * (1.0 - 1e-11))
    after = staggered.point_availability(rate.jump_times)
    np.testing.assert_allclose(rate.jumps, after - before, atol=1e-10)
    np.testing.assert_array_equal(rate.node_jumps["a"][[0, 2]], 0.0)
    np.testing.assert_array_equal(rate.node_jumps["b"][[1, 3]], 0.0)
    together = tested([0.0, 0.0]).availability_rate(21.0)
    np.testing.assert_allclose(
        together.node_jumps["a"], together.node_jumps["b"], rtol=1e-12
    )
    end = 12.0
    edges = np.concatenate([[0.0], rate.jump_times[rate.jump_times < end]])
    edges = np.append(edges, end)
    integral = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.linspace(lo, hi, 801)
        if hi < end:
            x[-1] = hi * (1.0 - 1e-11)
        values = staggered.availability_rate(x).rate
        integral += np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(x))
    jumps = rate.jumps[rate.jump_times < end].sum()
    change = staggered.point_availability(end) - staggered.point_availability(
        0.0
    )
    assert integral + jumps == pytest.approx(change, abs=1e-7)


def test_window_shares_with_crews_and_groups_reach_the_long_run():
    crews = RepairableRBD(
        PAIR_THEN_C,
        {"a": unit(E([0.1])), "b": unit(E([0.1])), "c": unit(E([0.02]))},
        repair_crews=1,
    )
    grouped = RepairableRBD(
        PAIR_THEN_C,
        {n: unit(E([0.1])) for n in "abc"},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    for rbd in (crews, grouped):
        long_run = rbd.barlow_proschan_importance()
        window = rbd.barlow_proschan_importance(window=[5.0, 1e4])
        assert set(window) == set(long_run)
        assert sum(v[0] for v in window.values()) == pytest.approx(1.0)
        for key, share in long_run.items():
            assert window[key][1] == pytest.approx(share, rel=1e-4)


def test_long_run_shares_of_the_failure_frequency():
    rbd = exponential_series({"a": 0.2, "b": 0.5})
    # Each fails at its rate while the other is up: 2/3 * 1/6 and
    # 5/6 * 1/3 of the frequency 7/18.
    shares = rbd.barlow_proschan_importance()
    assert shares == pytest.approx({"a": 2 / 7, "b": 5 / 7}, rel=1e-12)
    # A long window from new comes to the same.
    window = rbd.barlow_proschan_importance(window=1e4)
    assert window == pytest.approx(shares, rel=1e-6)
    with pytest.raises(ValueError, match="window"):
        rbd.barlow_proschan_importance(state={"a": NodeState(alive=False)})
    with pytest.raises(ValueError, match="positive"):
        rbd.barlow_proschan_importance(window=0.0)


def test_with_crews_and_groups_in_the_long_run():
    crews = RepairableRBD(
        PAIR_THEN_C,
        {"a": unit(E([0.1])), "b": unit(E([0.1])), "c": unit(E([0.02]))},
        repair_crews=1,
    )
    shares = crews.barlow_proschan_importance()
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["a"] == pytest.approx(shares["b"])
    grouped = RepairableRBD(
        PAIR_THEN_C,
        {n: unit(E([0.1])) for n in "abc"},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    shares = grouped.barlow_proschan_importance()
    assert set(shares) == {"a", "b", "c", ("a", "b")}
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares[("a", "b")] > 0.0


def test_window_shares_against_the_simulated_criticality():
    rbd = RepairableRBD(
        PAIR_THEN_C,
        {
            "a": unit(W([10, 2.5])),
            "b": unit(E([0.1])),
            "c": unit(W([30, 1.5]), E([0.5])),
        },
    )
    end = 40.0
    shares = rbd.barlow_proschan_importance(window=end)
    result = rbd.availability(end, mc_samples=4000, seed=3)
    simulated = result.criticalities.failure_criticality_index
    failures = rbd.expected_failures(end) * 4000
    for node, share in shares.items():
        p = simulated.per_system_failure[node]
        sd = np.sqrt(p * (1 - p) / failures)
        assert abs(share - p) < 4 * sd + 1e-3, (node, share, p)


def test_window_shares_with_crews_against_the_simulation():
    rbd = RepairableRBD(
        PAIR_THEN_C,
        {
            "a": unit(E([0.3])),
            "b": unit(E([0.2]), E([0.5])),
            "c": unit(E([0.05])),
        },
        repair_crews=1,
    )
    end = 40.0
    shares = rbd.barlow_proschan_importance(window=end)
    result = rbd.availability(
        end, mc_samples=4000, seed=5, control_variate=False
    )
    simulated = result.criticalities.failure_criticality_index
    failures = rbd.expected_failures(end) * 4000
    for node, share in shares.items():
        p = simulated.per_system_failure[node]
        sd = np.sqrt(p * (1 - p) / failures)
        assert abs(share - p) < 4 * sd + 1e-3, (node, share, p)


def test_a_change_far_smaller_than_the_availability_keeps_its_digits():
    mpmath = pytest.importorskip("mpmath")
    # A unit and a cold spare with a crew each: the availability falls by
    # 1e-11 an hour in the end, which rounding hides in values near 1.
    fails, mended = 1e-3, 4.0
    rbd = RepairableRBD(
        [("s", "pair"), ("pair", "t")],
        {
            "pair": {
                "reliability": E([fails]),
                "repairability": E([mended]),
                "standby": {"units": 2, "k": 1},
            }
        },
    )
    t = np.array([0.5, 1.5, 2.5])
    with mpmath.workdps(40):
        rates = mpmath.matrix(
            [
                [-fails, fails, 0],
                [mended, -mended - fails, fails],
                [0, 2 * mended, -2 * mended],
            ]
        )
        falls = [
            float((mpmath.expm(rates * float(x)) * rates)[0, 2]) for x in t
        ]
    assert rbd.availability_rate(t).rate == pytest.approx(
        -np.array(falls), rel=1e-6, abs=0.0
    )


def test_the_failures_by_the_next_number_after_a_time_settle():
    # Three that must all fail, the other two events not mattering. Along the
    # line between two times with no number between them rounding took some
    # of a failure away, and with it what the piece was allowed to be out by:
    # it was halved for ever.
    lives = {
        "a": surv.Gamma.from_params([90.2665079746816, 0.20403982076461455]),
        "b": surv.LogNormal.from_params(
            [6.401499654053495, 0.3427762819603475]
        ),
        "c": surv.Gamma.from_params([3.633370231648909, 0.007385127429722925]),
        "d": E([0.0007589901938756215], gamma=784.5706162498868),
        "e": surv.LogNormal.from_params(
            [6.172367435088991, 0.36842188784622104]
        ),
    }
    tree = FaultTree(
        {
            "g1": ("and", ["b", "d"]),
            "g2": ("or", ["a", "e"]),
            "g3": ("and", ["d", "a"]),
            "g4": ("vote", 2, ["d", "b", "c"]),
            "left": ("and", ["g1", "g2"]),
            "right": ("and", ["g3", "g4"]),
            "top": ("and", ["left", "right"]),
        },
        lives,
    )
    t = [784.6302734093765, 784.5710180126913, 800.0547306164121]
    t += [799.5673496714098, 2718.848970839075, 12124.808072372962]
    found = tree.barlow_proschan_importance(t)
    assert found["c"] == pytest.approx(0.0) == found["e"]
    begins, needed = 784.5706162498868, "abd"
    for i in (0, 2, 4):
        parts = {
            name: quad(
                lambda x: float(lives[name].df(x))
                * np.prod([lives[n].ff(x) for n in needed if n != name]),
                begins,
                t[i],
                limit=200,
                epsabs=0.0,
            )[0]
            for name in needed
        }
        for name in needed:
            right = parts[name] / sum(parts.values())
            assert found[name][i] == pytest.approx(right, rel=1e-6)


def test_few_later_failures_beside_many_dead_on_arrival():
    """Two in series, a tenth of the one dead on arrival: its share of the
    failures by a time at which it has all but none of its own."""
    late = surv.Weibull.from_params([1000.0, 6.0], f0=0.1)
    steady = surv.Exponential.from_params([1e-3])
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": late, "b": steady}
    )
    x = 5.0
    # As good as nothing has failed: each one's own chance of it by then.
    right = (x / 1000) ** 6 / (1e-3 * x)
    found = rbd.barlow_proschan_importance(x)["a"]
    assert found == pytest.approx(right, rel=5e-3)


def test_a_quantile_with_half_dead_on_arrival():
    """Half of them over at 0: the median is 0, and later shares are not."""
    half = surv.Exponential.from_params([1e-3], f0=0.5)
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": half})
    assert rbd.qf(0.5) == 0.0
    assert rbd.qf(0.75) == pytest.approx(1000 * np.log(2), rel=1e-9)


def test_the_rate_soon_after_the_start_asked_with_late():
    # A gamma life of shape 4 and exponential repairs: the availability falls
    # at the life's density less those back, ``f(t) - r int f(u) exp(-r (t -
    # u)) du``, worked out in 40 digits. Asked together with a late time, on
    # its grid, it was of the wrong sign after an hour.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Gamma.from_params([4, 0.004]),
                "repairability": E([1 / 300.0]),
            }
        },
    )
    x = np.array([1.0, 3.1, 17.7, 5000.0])
    right = [4.2460922538937725e-11, 1.2521740541890077e-9]
    right.append(2.1716585073876124e-7)
    falls = -rbd.availability_rate(x).rate
    np.testing.assert_allclose(falls[:3], right, rtol=2e-4)


@pytest.mark.parametrize("shape", [0.7, 1.5, 3.0])
@pytest.mark.parametrize("takes", [0.01, 1.0, 50.0])
def test_the_rate_just_after_a_repair_of_an_exact_time_is_over(shape, takes):
    # Those that failed a repair time ago are back at the rate they failed at,
    # which a steep life starts with no bound (it was 64% off soon after). A
    # second failure is one of a pair of lives, a repair time after them.
    life = W([1000.0, shape])
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": life,
                "repairability": surv.ExactEventTime.from_params(takes),
            }
        },
    )
    since = takes * np.array([1e-4, 1e-3, 1e-2, 0.1, 0.5])
    again = [
        quad(lambda u: life.df(u) * life.df(y - u), 0.0, y, points=[y / 2])[0]
        for y in since
    ]
    right = life.df(since) - life.df(takes + since) - again
    x = takes + since
    for given in (
        rbd.availability_rate(x).rate,
        rbd.availability_rate(np.append(x, 5000.0)).rate[:-1],
        np.array([rbd.availability_rate(t).rate for t in x]).ravel(),
    ):
        np.testing.assert_allclose(given, right, rtol=3e-4)
    if shape > 1.0:
        now = float(np.ravel(rbd.availability_rate(takes).rate)[0])
        assert now == pytest.approx(-float(life.df(takes)), rel=1e-4)
