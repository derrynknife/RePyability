"""Dynamic gates (PAND, SPARE, SEQ, FDEP) over repaired events, and repair
crews, in a ``FaultTree`` (``_ft_repairs``): the rules on histories worked
out by hand, the exact values against closed forms and small chains written
out, and the simulation against both and against a ``RepairableRBD``'s."""

import itertools
import math

import numpy as np
import pytest
import scipy.linalg
import surpyval as surv

from repyability import (
    FaultTree,
    MarkovComponent,
    PerfectReliability,
    RepairableRBD,
)
from repyability._ft_dynamic import Dynamic
from repyability._ft_repairs import Drawn, Rules, histories
from repyability.rbd.routes import Refused

E = surv.Exponential.from_params
FIXED = surv.ExactEventTime.from_params
#: Times over which the chains below settle.
T = np.array([0.0, 0.5, 3.0, 12.0, 60.0, 400.0])


def unit(rate, repair, **more):
    """An event of a constant failure rate, and repair rate."""
    return {"reliability": E([rate]), "repairability": E([repair]), **more}


def exactly(life, repair, **more):
    """An event that fails at the age ``life`` and is repaired in
    ``repair``, each time."""
    return {
        "reliability": FIXED(float(life)),
        "repairability": FIXED(float(repair)),
        **more,
    }


def spells(tree, end):
    """When the top event of a tree with nothing left to chance is in
    effect before ``end``: ``(start, stop)`` each time it is."""
    history = tree.availability(end, mc_samples=1)
    assert set(np.unique(history.availability)) <= {0.0, 1.0}
    change = np.diff(np.concatenate(([1.0], history.availability)))
    starts, stops = history.timeline[change < 0], history.timeline[change > 0]
    out = list(zip(starts.tolist(), [*stops.tolist(), end]))
    assert history.system_downtime == pytest.approx(
        sum(stop - start for start, stop in out)
    )
    return out


def flows(rates):
    """The generator of a chain of ``rates`` ``{(from, to): rate}``."""
    size = 1 + max(itertools.chain(*rates))
    flow = np.zeros((size, size))
    for (a, b), rate in rates.items():
        flow[a, b] += rate
        flow[a, a] -= rate
    return flow


def followed(rates, start, times):
    """The probabilities of the states of a chain of these ``rates`` at each
    of the ``times``, from the state ``start``."""
    flow = flows(rates)
    return np.array([scipy.linalg.expm(flow * t)[start] for t in times])


# -- the rules, by hand ---------------------------------------------------


def test_a_priority_and_counts_the_failures_its_inputs_are_down_with():
    """``a`` is down for [10, 30), [40, 60), [70, 90), [100, 120) and ``b``
    for [15, 18), [33, 36), [51, 54), [69, 72), [87, 90), [105, 108): both
    from ``b``'s failure but at 70, when ``a`` fails with ``b`` down."""
    events = {"a": exactly(10, 20), "b": exactly(15, 3)}
    in_order = FaultTree({"top": ("pand", ["a", "b"])}, events)
    assert spells(in_order, 115.0) == [
        (15.0, 18.0),
        (51.0, 54.0),
        (87.0, 90.0),
        (105.0, 108.0),
    ]
    other = FaultTree({"top": ("pand", ["b", "a"])}, events)
    assert spells(other, 115.0) == [(70.0, 72.0)]
    both = FaultTree({"top": ("and", ["b", "a"])}, events)
    assert spells(both, 115.0) == sorted(
        spells(in_order, 115.0) + spells(other, 115.0)
    )


def test_a_priority_and_ends_at_the_first_repair_and_starts_anew():
    """``a`` is down for [10, 12) and [22, 24), ``b`` for [11, 23) and
    ``c`` for [12, 40). At 12, ``c`` fails as ``a`` is repaired: failures
    first, so all are down in order, for no time. At 22, ``a`` fails again,
    now after the others: they are down together, and not in order."""
    events = {
        "a": exactly(10, 2),
        "b": exactly(11, 12),
        "c": exactly(12, 28),
    }
    tree = FaultTree({"top": ("pand", ["a", "b", "c"])}, events)
    history = tree.availability(30.0, mc_samples=1)
    assert history.system_failures == history.system_restorations == 1
    assert history.system_downtime == 0.0
    both = FaultTree({"top": ("and", [*"abc"])}, events)
    assert spells(both, 30.0) == [(22.0, 23.0)]


def test_what_a_trigger_takes_down_at_one_instant_is_in_order():
    """Both ways round: the pumps are out with their supply, and back with
    it, but for one that has failed on its own meanwhile."""
    events = {
        "supply": exactly(20, 5),
        "a": exactly(23, 4),
        "b": exactly(1000, 1),
    }
    for order in (["a", "b"], ["b", "a"]):
        tree = FaultTree(
            {
                "top": ("pand", order),
                "power": ("fdep", "supply", ["a", "b"]),
            },
            events,
        )
        # The supply is out for [20, 25), [45, 50); a, on its own, for
        # [23, 27) and [50, 54): at 50, as the supply is back.
        assert spells(tree, 60.0) == [(20.0, 25.0), (45.0, 50.0)]
    alone = FaultTree(
        {
            "top": ("or", ["out"]),
            "out": ("and", ["a", "x"]),
            "power": ("fdep", "supply", ["a"]),
        },
        {"supply": events["supply"], "a": events["a"], "x": 1.0},
    )
    assert spells(alone, 60.0) == [(20.0, 27.0), (45.0, 54.0)]


def test_a_repaired_primary_takes_over_and_its_spare_keeps_its_age():
    """The cold spare serves [10, 15) and [25, 30), and from 40, when it is
    10 old: it fails at 42, aged 12, and is out until 142. The primary is
    out for 5 of every 15."""
    tree = FaultTree(
        {"top": ("spare", ["duty", "spare"])},
        {"duty": exactly(10, 5), "spare": exactly(12, 100)},
    )
    assert spells(tree, 80.0) == [(42.0, 45.0), (55.0, 60.0), (70.0, 75.0)]


def test_a_warm_spare_ages_in_reserve_and_is_repaired_there():
    """At half its age a unit of time in reserve: 5 at 10, when it takes
    over, 9 at 14, when the primary is back, and 12 at 20, when it fails in
    reserve. The primary is out from 24, and the spare back, new, at 26."""
    tree = FaultTree(
        {"top": ("spare", 0.5, ["duty", "spare"])},
        {"duty": exactly(10, 4), "spare": exactly(12, 6)},
    )
    # From 26 it serves until 28 (aged 2); in reserve until 38 (aged 7);
    # and serves until 42 (aged 11), failing in reserve at 44, and is back
    # at 50; the primary is out for [52, 56).
    assert spells(tree, 57.0) == [(24.0, 26.0)]
    result = tree.availability(57.0, mc_samples=1)
    assert result.node_downtime == {"duty": 4 * 4.0, "spare": 2 * 6.0}


def test_a_repaired_spare_listed_before_the_one_at_work_relieves_it():
    """The primary is out for good. The first spare serves [5, 15) and is
    repaired by 18; the second serves [15, 18) meanwhile, [28, 31), [41,
    44), ... and has only 7 in it: from 54, aged 9 less, it fails at 55."""
    tree = FaultTree(
        {"top": ("spare", ["duty", "first", "second"])},
        {
            "duty": exactly(5, 1000),
            "first": exactly(10, 3),
            "second": exactly(10, 100),
        },
    )
    assert spells(tree, 60.0) == [(55.0, 57.0)]


def test_a_spare_goes_to_the_gate_listed_first_once_it_is_free():
    """Three pumps share a spare, which serves whichever fails first and is
    not taken from it: ``one`` from 10 to 30; then ``two``, out since 12,
    though ``three`` has been out since 11; and ``one``, out again from 40,
    only once ``two`` is back at 52."""
    tree = FaultTree(
        {
            "top": ("or", ["one", "two", "three"]),
            "one": ("spare", ["a", "s"]),
            "two": ("spare", ["b", "s"]),
            "three": ("spare", ["c", "s"]),
        },
        {
            "a": exactly(10, 20),
            "b": exactly(12, 40),
            "c": exactly(11, 60),
            "s": exactly(500, 1),
        },
        top="top",
    )
    # Hour by hour, in the middle of each.
    seen = tree.gate_probabilities(
        np.arange(60) + 0.5, method="simulate", mc_samples=1
    )
    assert np.flatnonzero(seen["one"]).tolist() == [*range(40, 52)]
    assert np.flatnonzero(seen["two"]).tolist() == [*range(12, 30)]
    assert np.flatnonzero(seen["three"]).tolist() == [*range(11, 60)]


def test_a_sequence_s_clock_stands_still_while_the_one_before_works():
    """The second ages for [10, 15) and from 25, and fails at 27, aged 7;
    new at 31, it ages for [40, 45) and from 55, and fails at 57."""
    tree = FaultTree(
        {"top": ("seq", ["first", "second"])},
        {"first": exactly(10, 5), "second": exactly(7, 4)},
    )
    assert spells(tree, 65.0) == [(27.0, 30.0), (57.0, 60.0)]


def test_a_failed_event_waits_for_a_crew_by_priority():
    """One crew, busy with ``a`` for [10, 20). Out meanwhile, ``b`` since
    12 and ``c`` since 14: in turn, ``b`` is served until 22 and ``c`` until
    27; by priority, ``c`` until 25 and ``b`` until 27."""
    events = {"a": exactly(10, 10), "b": exactly(12, 2), "c": exactly(14, 5)}
    for priority, until in ((0, (22.0, 27.0)), (1, (27.0, 25.0))):
        for event, back in zip("bc", until):
            tree = FaultTree(
                {
                    "top": ("and", ["seen", event]),
                    "seen": ("or", ["always", "a", "b", "c"]),
                },
                {
                    **events,
                    "c": {**events["c"], "priority": priority},
                    "always": 1.0,
                },
                repair_crews=1,
            )
            start = {"b": 12.0, "c": 14.0}[event]
            assert spells(tree, 28.0) == [(start, back)]


def in_order(*pairs):
    """A tree's top over a gate ``flow`` and a PAND of each of the pairs."""
    names = ["".join(pair) for pair in pairs]
    return {
        "top": ("or", ["flow", *names]),
        **{name: ("pand", [*pair]) for name, pair in zip(names, pairs)},
    }


POOL = {
    "top": ("or", ["flow", "other"]),
    "flow": ("spare", ["p", "s", "r"]),
    "other": ("spare", ["q", "s", "r"]),
}


@pytest.mark.parametrize("chances", ["", "s", "pr"])
@pytest.mark.parametrize(
    "gates",
    [
        *(
            {**in_order("ps", "sp", "rs"), "flow": (*kind, ["p", "s", "r"])}
            for kind in [
                ("spare",),
                ("spare", 0.5),
                ("spare", 1.0),
                ("seq",),
                ("pand",),
            ]
        ),
        POOL,
        {**POOL, "other": ("spare", ["q", "r", "s"])},
        {
            name: (kind, *([0.5] * (kind == "spare")), xs)
            for name, (kind, xs) in POOL.items()
        },
        {**POOL, "at once": ("fdep", "t", ["p", "q"])},
        {
            **in_order("ps", "sq"),
            "flow": ("spare", ["both", "s", "r"]),
            "both": ("and", ["p", "q"]),
        },
    ],
)
def test_where_nothing_is_repaired_it_is_as_without_repairs(gates, chances):
    """Every way the lives may be, each 0, 1, 2 or 4 or without end (a
    probability's 0 or without end): the times each gate and event occurs,
    by these rules and by the other simulation (``_ft_dynamic``)."""
    life = E([1.0])
    inputs = [x for _, *before, xs in gates.values() for x in (*before, *xs)]
    events = [x for x in dict.fromkeys(inputs) if x not in (*gates, 0.5, 1.0)]
    dynamic = Dynamic(
        FaultTree(gates, {e: 0.5 if e in chances else life for e in events})
    )
    lives = [
        [0.0, math.inf] if e in chances else [0.0, 1.0, 2.0, 4.0, math.inf]
        for e in events
    ]
    ways = dict(zip(events, np.array([*itertools.product(*lives)]).T))
    dynamic._lives = lambda *_: ways
    times = dynamic._simulated("top", 1, None)
    rules = Rules(dynamic, "top", {})
    held = [ways[e] == (0.0 if e in chances else -1.0) for e in rules.events]
    draws = {
        i: Drawn(lambda rows, e=e: ways[e][rows], None)
        for i, e in enumerate(rules.events)
        if e not in chances
    }
    places = [*rules.events, *rules.gates]
    began = np.full((len(held[0]), len(places)), math.inf)
    for rows, start, _, now in histories(
        rules, draws, np.column_stack(held), 100.0
    ):
        at = np.where(now, start[:, None], math.inf)
        began[rows] = np.minimum(began[rows], at)
    assert {*rules.gates} <= {*times}
    for i, place in enumerate(places):
        if place in times:
            np.testing.assert_array_equal(times[place], began[:, i], place)


# -- the exact values -----------------------------------------------------


def test_two_in_order_against_the_chain_written_out():
    """The states: neither down, ``a``, ``b``, both in order, both not."""
    la, lb, ma, mb = 0.02, 0.05, 0.3, 0.7
    tree = FaultTree(
        {"top": ("pand", ["a", "b"])}, {"a": unit(la, ma), "b": unit(lb, mb)}
    )
    rates = {
        **{(0, 1): la, (0, 2): lb, (1, 0): ma, (2, 0): mb},
        **{(1, 3): lb, (2, 4): la},
        **{(3, 1): mb, (3, 2): ma, (4, 1): mb, (4, 2): ma},
    }
    p = followed(rates, 0, T)
    np.testing.assert_allclose(tree.point_unavailability(T), p[:, 3], 1e-9)
    np.testing.assert_allclose(tree.failure_frequency(T), lb * p[:, 1], 1e-9)
    np.testing.assert_allclose(
        tree.vesely_rate(T), lb * p[:, 1] / (1 - p[:, 3]), 1e-9
    )
    qa, qb = la / (la + ma), lb / (lb + mb)
    assert tree.mean_unavailability() == pytest.approx(
        qa * qb * mb / (ma + mb), rel=1e-12
    )
    assert tree.system_failure_frequency() == pytest.approx(
        qa * lb * (1 - qb), rel=1e-12
    )
    # By the frequency's integral, over a window and since it settled.
    grid = np.linspace(0.0, 12.0, 4001)
    step = scipy.linalg.expm(flows(rates) * grid[1])
    state, rate = np.eye(5)[0], []
    for _ in grid:
        rate.append(lb * state[1])
        state = state @ step
    area = np.trapezoid(rate, grid)
    assert tree.expected_failures(12.0) == pytest.approx(area, rel=1e-5)
    late = tree.expected_failures([4000.0, 5000.0])
    assert late[1] - late[0] == pytest.approx(
        1000 * tree.system_failure_frequency(), rel=1e-9
    )


@pytest.mark.parametrize("n", [3, 5])
def test_many_in_order_in_the_long_run(n):
    """All are down, each since a time ago that is exponential at its own
    repair rate, and in order where the last is the latest of all, the one
    before it the latest of the rest, and so on."""
    lives = [0.01, 0.03, 0.02, 0.05, 0.04][:n]
    repairs = [0.4, 0.2, 0.9, 0.5, 0.3][:n]
    names = "abcde"[:n]
    tree = FaultTree(
        {"top": ("pand", [*names])},
        {e: unit(*rates) for e, *rates in zip(names, lives, repairs)},
    )
    down = math.prod(la / (la + mu) for la, mu in zip(lives, repairs))
    order = math.prod(repairs[k] / sum(repairs[: k + 1]) for k in range(1, n))
    assert tree.mean_unavailability() == pytest.approx(down * order, rel=1e-10)


@pytest.mark.parametrize("dormancy", [0.0, 0.3, 1.0])
def test_a_spare_of_unlike_units_against_the_chain_written_out(dormancy):
    """The states: both units well, the primary down, the spare down (in
    reserve), both. The primary works whenever it is well."""
    lp, ls, mp, ms = 0.05, 0.2, 0.5, 0.25
    tree = FaultTree(
        {"top": ("spare", dormancy, ["p", "s"])},
        {"p": unit(lp, mp), "s": unit(ls, ms)},
    )
    rates = {
        **{(0, 1): lp, (0, 2): dormancy * ls, (1, 0): mp, (2, 0): ms},
        **{(1, 3): ls, (2, 3): lp, (3, 1): ms, (3, 2): mp},
    }
    p = followed(rates, 0, T)
    np.testing.assert_allclose(tree.point_unavailability(T), p[:, 3], 1e-9)
    w = ls * p[:, 1] + lp * p[:, 2]
    np.testing.assert_allclose(tree.failure_frequency(T), w, 1e-9)
    ever = scipy.linalg.null_space(flows(rates).T)[:, 0]
    ever = ever / ever.sum()
    assert tree.mean_unavailability() == pytest.approx(ever[3], rel=1e-9)
    assert tree.system_failure_frequency() == pytest.approx(
        ls * ever[1] + lp * ever[2], rel=1e-9
    )


@pytest.mark.parametrize("dormancy", [0.0, 0.4])
def test_alike_units_agree_with_a_diagram_s_standby_group(dormancy):
    """A diagram's spare runs on once the primary is repaired: with alike
    units of constant rates, which of them works makes no difference."""
    pump = unit(0.02, 0.4)
    tree = FaultTree(
        {"top": ("spare", dormancy, ["a", "b", "c"])},
        dict.fromkeys("abc", pump),
    )
    diagram = RepairableRBD(
        [("s", "pumps"), ("pumps", "t")],
        {
            "pumps": {
                **pump,
                "standby": {"units": 3, "k": 1, "dormancy_factor": dormancy},
            }
        },
    )
    for name in ("mean_unavailability", "system_failure_frequency"):
        assert getattr(tree, name)() == pytest.approx(
            getattr(diagram, name)(), rel=1e-9
        )
    np.testing.assert_allclose(
        tree.point_unavailability(T), diagram.point_unavailability(T), 1e-8
    )
    np.testing.assert_allclose(
        tree.expected_failures(T), diagram.expected_failures(T), 1e-7
    )


def test_a_sequence_against_the_chain_written_out():
    """The states: both well, the first down, the second (the first being
    back), both. The second fails only while the first is down."""
    la, lb, ma, mb = 0.05, 0.3, 0.4, 0.2
    tree = FaultTree(
        {"top": ("seq", ["a", "b"])}, {"a": unit(la, ma), "b": unit(lb, mb)}
    )
    rates = {
        **{(0, 1): la, (1, 0): ma, (1, 3): lb, (2, 0): mb, (2, 3): la},
        **{(3, 1): mb, (3, 2): ma},
    }
    p = followed(rates, 0, T)
    np.testing.assert_allclose(tree.point_unavailability(T), p[:, 3], 1e-9)
    np.testing.assert_allclose(
        tree.failure_frequency(T), lb * p[:, 1] + la * p[:, 2], 1e-9
    )


def test_a_part_is_one_event_of_the_static_tree_above_it():
    """A PAND beside a valve, and an event that is a probability in it: the
    part's own value, and the tree's from it."""
    pair = {"a": unit(0.02, 0.3), "b": unit(0.05, 0.7)}
    alone = FaultTree({"g": ("pand", ["a", "b"])}, pair)
    tree = FaultTree(
        {"top": ("or", ["g", "v", "stuck"]), "g": ("pand", ["a", "b"])},
        {**pair, "v": unit(0.01, 0.2), "stuck": 0.003},
    )
    valve = FaultTree({"g": ("or", ["v"])}, {"v": unit(0.01, 0.2)})
    q, v = alone.point_unavailability(T), valve.point_unavailability(T)
    np.testing.assert_allclose(
        tree.point_unavailability(T),
        1 - (1 - q) * (1 - v) * (1 - 0.003),
        1e-12,
    )
    w = 0.997 * (
        alone.failure_frequency(T) * (1 - v)
        + valve.failure_frequency(T) * (1 - q)
    )
    np.testing.assert_allclose(tree.failure_frequency(T), w, 1e-9)
    np.testing.assert_allclose(tree.gate_probabilities(T)["g"], q, 1e-12)
    # A guard out from the start with a chance: the hazard is always after.
    hazard, chance = unit(0.05, 0.7), 0.25
    given = FaultTree(
        {"g": ("pand", ["guard", "hazard"])},
        {"guard": chance, "hazard": hazard},
    )
    ever = 0.05 / 0.75
    assert given.mean_unavailability() == pytest.approx(chance * ever, 1e-12)
    np.testing.assert_allclose(
        given.point_unavailability(T),
        chance * ever * -np.expm1(-0.75 * T),
        1e-9,
    )


def test_events_that_are_certain_or_never_fail():
    """A guard that is out for sure or never, a pump that never fails, and
    an order of events that are both probabilities, down from the start."""
    hazard = unit(0.05, 0.7)
    order = {"top": ("pand", ["guard", "hazard"])}
    alone = FaultTree({"top": ("or", ["hazard"])}, {"hazard": hazard})
    out = FaultTree(order, {"guard": 1.0, "hazard": hazard})
    np.testing.assert_allclose(
        out.point_unavailability(T), alone.point_unavailability(T), 1e-12
    )
    good = {"reliability": PerfectReliability, "repairability": E([1.0])}
    for never in (0.0, good):
        tree = FaultTree(order, {"guard": never, "hazard": hazard})
        assert tree.mean_unavailability() == 0.0
        assert tree.expected_failures(50.0) == 0.0
        assert tree.availability(50.0, mc_samples=5).system_failures == 0
    flow = FaultTree(
        {"top": ("spare", ["duty", "standby"])},
        {"duty": hazard, "standby": good},
    )
    assert flow.system_failure_frequency() == 0.0
    beside = FaultTree(
        {"top": ("or", ["both", "hazard"]), "both": ("pand", ["a", "b"])},
        {"a": 0.5, "b": 0.3, "hazard": hazard},
    )
    assert beside.mean_unavailability() == pytest.approx(
        1 - (1 - 0.15) * (1 - 0.05 / 0.75), rel=1e-12
    )
    size = 20_000
    within(
        beside.gate_probabilities(
            [0.0, 9.0], method="simulate", mc_samples=size, seed=1
        )["both"],
        0.15,
        size,
    )


def test_a_tiny_chance_keeps_its_digits():
    """Four in order, once in 1e20 of the time: worked out as itself."""
    tree = FaultTree(
        {"top": ("pand", [*"abcd"])}, dict.fromkeys("abcd", unit(1e-5, 1.0))
    )
    right = (1e-5 / (1 + 1e-5)) ** 4 / math.factorial(4)
    assert tree.mean_unavailability() == pytest.approx(right, rel=1e-9)
    assert tree.point_unavailability(1e3) == pytest.approx(right, rel=1e-6)
    # Early, each has just failed, in turn: (lambda t)^4 / 4!.
    early = tree.point_unavailability(1e-4)
    assert early == pytest.approx((1e-5 * 1e-4) ** 4 / 24, rel=1e-3)


def test_repairs_in_no_time_leave_no_time_down():
    """A guard put right at once is never down with the hazard; the hazard
    that is put right at once finds it down a share of the time."""
    guard, hazard = unit(0.1, 0.4), {**unit(0.3, 1.0)}
    at_once = {**hazard, "repairability": "instant"}
    tree = FaultTree(
        {"top": ("pand", ["guard", "hazard"])},
        {"guard": guard, "hazard": at_once},
    )
    assert tree.mean_unavailability() == 0.0
    assert tree.system_failure_frequency() == pytest.approx(0.3 * 0.2)
    other = FaultTree(
        {"top": ("pand", ["guard", "hazard"])},
        {"guard": {**guard, "repairability": "instant"}, "hazard": hazard},
    )
    assert other.mean_unavailability() == 0.0
    assert other.system_failure_frequency() == 0.0
    played = tree.availability(1000.0, mc_samples=200, seed=1)
    assert played.system_downtime == 0.0
    expected = 200 * tree.expected_failures(1000.0)
    assert abs(played.system_failures - expected) < 5 * math.sqrt(expected)


@pytest.mark.parametrize("factor", [1e-6, 1e6])
def test_the_values_scale_with_the_unit_of_time(factor):
    def tree(scale):
        return FaultTree(
            {
                "top": ("or", ["order", "flow"]),
                "order": ("pand", ["a", "b"]),
                "flow": ("spare", 0.2, ["c", "d"]),
            },
            {
                e: unit(rate / scale, 0.5 / scale)
                for e, rate in zip("abcd", (0.01, 0.04, 0.02, 0.03))
            },
        )

    one, other = tree(1.0), tree(factor)
    np.testing.assert_allclose(
        other.point_unavailability(T * factor),
        one.point_unavailability(T),
        1e-9,
    )
    np.testing.assert_allclose(
        other.failure_frequency(T * factor) * factor,
        one.failure_frequency(T),
        1e-9,
    )
    assert other.mean_unavailability() == pytest.approx(
        one.mean_unavailability(), rel=1e-9
    )


# -- repair crews ---------------------------------------------------------


def crew_tree(crews, repeated=False, **priorities):
    """A 2-out-of-3 with a fourth part in series, sharing the crews."""
    rates = {"a": (0.05, 0.4), "b": (0.02, 0.3), "c": (0.08, 0.9)}
    events = {
        **{e: unit(*rates[e]) for e in rates},
        "d": unit(0.01, 0.2),
    }
    for event, priority in priorities.items():
        events[event]["priority"] = priority
    gates = {"top": ("or", ["two", "d"]), "two": ("vote", 2, [*"abc"])}
    if repeated:
        gates["top"] = ("or", ["two", "d", "pair"])
        gates["pair"] = ("and", ["a", "d"])
    return FaultTree(gates, events, repair_crews=crews)


@pytest.mark.parametrize("priorities", [{}, {"d": 2, "b": 1}])
@pytest.mark.parametrize("crews", [1, 2, 3])
def test_crews_agree_with_the_diagram_that_shares_them(crews, priorities):
    tree = crew_tree(crews, **priorities)
    diagram = tree.to_repairable_rbd()
    assert diagram.repair_crews == crews
    assert tree.mean_unavailability() == pytest.approx(
        diagram.mean_unavailability(), rel=1e-9
    )
    assert tree.system_failure_frequency() == pytest.approx(
        diagram.system_failure_frequency(), rel=1e-9
    )
    np.testing.assert_allclose(
        tree.point_unavailability(T), diagram.point_unavailability(T), 1e-8
    )
    np.testing.assert_allclose(
        tree.expected_failures(T), diagram.expected_failures(T), 1e-7
    )


@pytest.mark.parametrize("crews", [None, 1, 2])
@pytest.mark.parametrize(
    "lives", ["exponential", "wearing", "at once", "dead on arrival"]
)
def test_the_histories_are_the_diagram_s_own(crews, lives):
    """The same seed draws the same history, event by event."""
    tree = crew_tree(crews, d=1)
    if lives != "exponential":
        models = {
            "wearing": {
                "reliability": surv.Weibull.from_params([30.0, 2.0]),
                "repairability": surv.LogNormal.from_params([0.5, 1.0]),
            },
            # Failures and repairs that fall at one instant.
            "at once": {"reliability": FIXED(6.0), "repairability": FIXED(3)},
            # Units back at one instant, the first of them dead before the
            # next is in.
            "dead on arrival": {
                "reliability": surv.Weibull.from_params([30.0, 2.0], f0=0.5),
                "repairability": FIXED(3),
            },
        }[lives]
        tree = FaultTree(
            tree.gates,
            {
                e: {**model, **(models if e in "acd" else {})}
                for e, model in tree.events.items()
            },
            repair_crews=crews,
        )
    one = tree.availability(200.0, mc_samples=50, seed=4)
    other = tree.to_repairable_rbd().availability(
        200.0,
        mc_samples=50,
        seed=4,
        engine="python",
        control_variate=False,
        conditional=False,
    )
    np.testing.assert_allclose(one.uptimes, other.uptimes, rtol=1e-12)
    assert one.system_failures == other.system_failures
    assert one.system_restorations == other.system_restorations
    np.testing.assert_allclose(one.timeline, other.timeline, rtol=1e-12)
    np.testing.assert_allclose(one.availability, other.availability)
    for event in "abcd":
        assert one.node_downtime[event] == pytest.approx(
            other.node_downtime[event], rel=1e-12
        )


def test_one_crew_for_two_against_the_chain_written_out():
    """An event that feeds two gates, which no diagram draws: the states,
    none down, ``a`` or ``b`` alone, and both with the crew at either."""
    la, lb, ma, mb = 0.1, 0.2, 0.5, 0.8
    gates = {
        "top": ("and", ["one", "two"]),
        "one": ("or", ["a", "c"]),
        "two": ("or", ["b", "a"]),
    }
    events = {"a": unit(la, ma), "b": unit(lb, mb), "c": 0.3}
    tree = FaultTree(gates, events, repair_crews=1)
    rates = {
        **{(0, 1): la, (0, 2): lb, (1, 0): ma, (2, 0): mb},
        **{(1, 3): lb, (2, 4): la, (3, 2): ma, (4, 1): mb},
    }
    p = followed(rates, 0, T)
    q = p[:, [1, 3, 4]].sum(axis=1) + 0.3 * p[:, 2]
    np.testing.assert_allclose(tree.point_unavailability(T), q, 1e-9)
    # First b, then a: with c out, the top is on already.
    w = la * p[:, 0] + 0.7 * la * p[:, 2] + 0.3 * lb * p[:, 0]
    np.testing.assert_allclose(tree.failure_frequency(T), w, 1e-9)
    # By priority, a taken before b only once the crew is free.
    first = FaultTree(
        gates, {**events, "a": unit(la, ma, priority=1)}, repair_crews=1
    )
    np.testing.assert_allclose(first.point_unavailability(T), q, 1e-9)


def test_a_not_gate_with_one_crew_has_its_frequency():
    """In effect with ``a`` down and ``b`` not, and so begun by a failure
    of ``a`` or by a repair of ``b``."""
    la, lb, ma, mb = 0.1, 0.2, 0.5, 0.8
    tree = FaultTree(
        {"top": ("and", ["a", "not b"]), "not b": ("not", ["b"])},
        {"a": unit(la, ma), "b": unit(lb, mb)},
        repair_crews=1,
    )
    rates = {
        **{(0, 1): la, (0, 2): lb, (1, 0): ma, (2, 0): mb},
        **{(1, 3): lb, (2, 4): la, (3, 2): ma, (4, 1): mb},
    }
    p = followed(rates, 0, T)
    np.testing.assert_allclose(tree.point_unavailability(T), p[:, 1], 1e-9)
    np.testing.assert_allclose(
        tree.failure_frequency(T), la * p[:, 0] + mb * p[:, 4], 1e-9
    )


def test_enough_crews_change_nothing():
    alone, enough = crew_tree(None, True), crew_tree(4, True)
    np.testing.assert_array_equal(
        alone.point_unavailability(T), enough.point_unavailability(T)
    )
    assert alone.birnbaum_importance(5.0) == enough.birnbaum_importance(5.0)
    with pytest.raises(NotImplementedError, match="wait for a crew"):
        crew_tree(3, True).birnbaum_importance(5.0)


# -- simulated ------------------------------------------------------------


def within(estimate, right, size, sigmas=5.0):
    error = np.sqrt(right * (1 - right) / size)
    np.testing.assert_array_less(
        np.abs(estimate - right), sigmas * error + 1 / size
    )


@pytest.mark.parametrize(
    "gates, crews",
    [
        ({"top": ("spare", 0.4, ["a", "b", "c"])}, None),
        ({"top": ("spare", 0.4, ["a", "b", "c"])}, 1),
        ({"top": ("pand", ["a", "b", "c"])}, None),
        ({"top": ("seq", ["a", "b", "c"])}, None),
        (
            {
                "top": ("or", ["one", "two"]),
                "one": ("spare", ["a", "s"]),
                "two": ("spare", ["b", "s"]),
            },
            None,
        ),
        (
            {
                "top": ("pand", ["one", "c"]),
                "one": ("spare", 1.0, ["both", "s"]),
                "both": ("or", ["a", "b"]),
            },
            2,
        ),
    ],
)
def test_the_simulation_agrees_with_the_chain(gates, crews):
    rates = {"a": 0.2, "b": 0.3, "c": 0.25, "s": 0.1}
    used = {x for _, *_, inputs in gates.values() for x in inputs}
    tree = FaultTree(
        gates,
        {e: unit(rate, 0.6) for e, rate in rates.items() if e in used},
        repair_crews=crews,
    )
    size, times = 20_000, np.array([1.0, 5.0, 30.0])
    right = tree.gate_probabilities(times)
    found = tree.gate_probabilities(
        times, method="simulate", mc_samples=size, seed=3
    )
    assert list(found) == list(right)
    for gate, chance in right.items():
        within(found[gate], chance, size)
    played = tree.availability(30.0, mc_samples=size, seed=5)
    share = 1 - played.sample_mean_availability
    error = np.std(played.uptimes) / 30.0 / math.sqrt(size)
    assert abs(share - tree.mean_unavailability(30.0)) < 5 * error
    count = tree.expected_failures(30.0)
    assert abs(played.system_failures / size - count) < 5 * math.sqrt(
        2 * count / size
    )


def dead_or_lasting(share, repair):
    """An event dead on arrival with a chance ``share``, each time, and
    otherwise never down; repaired in ``repair``."""
    return {
        "reliability": surv.Weibull.from_params([1e9, 2.0], f0=share),
        "repairability": FIXED(float(repair)),
    }


def test_units_back_at_one_instant_come_back_one_at_a_time():
    """Both are dead at 0 with a chance of 1/4, and are then back at 3: the
    first, which ends it, and is dead again before the second is in (1/2),
    which begins it anew; then the second, dead too (1/4)."""
    unit = dead_or_lasting(0.5, 3)
    tree = FaultTree({"top": ("and", ["a", "b"])}, {"a": unit, "b": unit})
    assert tree.expected_failures(4.0) == pytest.approx(7 / 16, rel=1e-9)
    size = 20_000
    played = tree.availability(4.0, mc_samples=size, seed=1)
    assert abs(played.system_failures / size - 7 / 16) < 0.03


def test_what_goes_down_at_one_instant_is_in_order():
    """The spare, dead on arrival, is called on as the duty unit goes, at
    10, and with nothing repaired too; the guard is put back dead, at 7, as
    the hazard comes."""
    pumps = {"duty": FIXED(10.0), "spare": FIXED(0.0)}
    for events in (pumps, {**pumps, "duty": exactly(10, 5)}):
        for order in ("duty", "spare"), ("spare", "duty"):
            tree = FaultTree(
                {
                    "top": ("or", ["seen", "none"]),
                    "seen": ("pand", [*order]),
                    "none": ("spare", ["duty", "spare"]),
                },
                events,
            )
            at = tree.gate_probabilities(
                [9.0, 11.0], method="simulate", mc_samples=1
            )
            np.testing.assert_array_equal(at["seen"], [0.0, 1.0])
    back_dead = FaultTree(
        {"harm": ("pand", ["guard", "hazard"])},
        {"guard": exactly(0, 7), "hazard": exactly(7, 2)},
    )
    assert spells(back_dead, 8.0) == [(7.0, 8.0)]


def test_a_probability_in_a_sequence_waits_its_turn():
    """With a chance ``c`` the second is down for good once the first has
    failed, and from then on the first and the third fail and are repaired
    each on its own. The states then: neither called on, the first down,
    the third, both; and none."""
    la, lb, ma, mb, c = 0.05, 0.2, 0.5, 0.25, 0.3
    tree = FaultTree(
        {"top": ("seq", ["a", "chance", "b"])},
        {"a": unit(la, ma), "chance": c, "b": unit(lb, mb)},
    )
    rates = {
        **{(0, 1): la, (1, 4): ma, (1, 3): lb, (2, 3): la, (2, 4): mb},
        **{(3, 2): ma, (3, 1): mb, (4, 1): la, (4, 2): lb},
    }
    p = c * followed(rates, 0, T)
    np.testing.assert_allclose(tree.point_unavailability(T), p[:, 3], 1e-9)
    w = lb * p[:, 1] + la * p[:, 2]
    np.testing.assert_allclose(tree.failure_frequency(T), w, 1e-9)
    qa, qb = la / (la + ma), lb / (lb + mb)
    assert tree.mean_unavailability() == pytest.approx(c * qa * qb, rel=1e-12)
    assert tree.system_failure_frequency() == pytest.approx(
        c * qa * qb * (ma + mb), rel=1e-12
    )


def test_a_cold_spare_dead_on_arrival_is_found_when_it_is_called_on():
    """Until then it is up, as an event too. The duty unit is down for [10,
    12) and [22, 24); its spare, dead with a chance of 1/2, is called on at
    10, and if it was dead is back at 13, dead again with that chance."""
    tree = FaultTree(
        {
            "top": ("or", ["none", "spare down"]),
            "none": ("spare", ["duty", "standby"]),
            "spare down": ("and", ["standby"]),
        },
        {"duty": exactly(10, 2), "standby": dead_or_lasting(0.5, 3)},
    )
    size = 20_000
    found = tree.gate_probabilities(
        [5.0, 11.0, 12.5, 14.0, 23.0],
        method="simulate",
        mc_samples=size,
        seed=1,
    )
    within(found["none"], np.array([0, 1 / 2, 0, 0, 1 / 4]), size)
    within(found["spare down"], np.array([0, 1 / 2, 1 / 2, 0, 1 / 4]), size)
    # In reserve, a warm one runs: it is found as it is put there, back at
    # 3, 6 and 9 until it lives.
    warm = FaultTree(
        {**tree.gates, "none": ("spare", 0.1, ["duty", "standby"])},
        tree.events,
    ).gate_probabilities([1.0, 5.0, 11.0], method="simulate", mc_samples=size)
    within(warm["spare down"], np.array([1 / 2, 1 / 4, 1 / 16]), size)
    within(warm["none"], np.array([0, 0, 1 / 16]), size)


@pytest.mark.parametrize("dormancy", [0.3, 1.0])
def test_alike_units_some_dead_on_arrival_are_a_diagram_s_standby_group(
    dormancy,
):
    """In a warm reserve a dead unit is found as it comes in, whichever of
    the two works. (In a cold one it is found once it works, and a SPARE's
    repaired primary does so at once, where a diagram's unit at work runs
    on.)"""
    pump = {
        "reliability": E([0.01], f0=0.3),
        "repairability": FIXED(3.0),
    }
    tree = FaultTree(
        {"top": ("spare", dormancy, ["a", "b"])}, {"a": pump, "b": pump}
    )
    group = {"units": 2, "k": 1, "dormancy_factor": dormancy}
    diagram = RepairableRBD(
        [("s", "pumps"), ("pumps", "t")],
        {"pumps": {**pump, "standby": group}},
    )
    size, end = 20_000, 300.0
    one = tree.availability(end, mc_samples=size, seed=1)
    other = diagram.availability(end, mc_samples=size, seed=2)
    spread = np.std(one.uptimes) * math.sqrt(2 / size)
    assert abs(np.mean(one.uptimes) - np.mean(other.uptimes)) < 5 * spread
    counts = [x.system_failures / size for x in (one, other)]
    assert abs(counts[0] - counts[1]) < 5 * math.sqrt(4 * counts[0] / size)


def test_units_dead_on_arrival_and_units_that_never_fail():
    """Both of a pair are dead from the start with the product of their
    chances. And of units half of which never fail, one after another fails
    until one does not: once, on average, with a variance of 2."""
    dead = {
        event: {
            "reliability": surv.Weibull.from_params([1e4, 2.0], f0=share),
            "repairability": FIXED(5.0),
        }
        for event, share in (("a", 0.4), ("b", 0.3))
    }
    pair = FaultTree({"top": ("spare", ["a", "b"])}, dead)
    size = 20_000
    within(
        pair.top_event_probability(
            [0.0, 4.0], method="simulate", mc_samples=size, seed=1
        ),
        np.array([0.12, 0.12]),
        size,
    )
    # A repaired unit too is dead with that chance: at 5, both again.
    within(
        pair.top_event_probability(
            5.0, method="simulate", mc_samples=size, seed=1
        ),
        0.12**2,
        size,
    )
    half = {
        "reliability": surv.Weibull.from_params([20.0, 2.0], lfp_p=0.5),
        "repairability": E([1.0]),
    }
    after = FaultTree(
        {"top": ("pand", ["always", "a"])}, {"always": 1.0, "a": half}
    )
    played = after.availability(5_000.0, mc_samples=size, seed=2)
    assert abs(played.system_failures / size - 1) < 5 * math.sqrt(2 / size)


def test_what_is_in_effect_from_the_start_is_no_occurrence():
    """An event that is down for good in three histories in ten: the top
    event is in effect all through those, and comes into effect as often as
    the pump fails in the others."""
    down, size = 0.3, 4_000
    alone = FaultTree({"top": ("or", ["pump"])}, {"pump": unit(0.2, 1.0)})
    tree = FaultTree(
        {"top": ("or", ["blocked", "pump"])}, {**alone.events, "blocked": down}
    )
    played = tree.availability(5.0, mc_samples=size, seed=3)
    right = (1 - down) * alone.expected_failures(5.0)
    assert right == pytest.approx(tree.expected_failures(5.0), rel=1e-9)
    # A history's count varies by less than the pump's own would, and with
    # whether it is one of the three.
    spread = math.sqrt(right + down / (1 - down) * right**2)
    error = 5 * spread / math.sqrt(size)
    assert abs(played.system_failures / size - right) < error


def test_a_life_that_is_not_repaired_and_one_that_is():
    """A guard that is not repaired, and a hazard that is: in effect where
    the guard was out before the hazard came."""
    hazard = unit(0.2, 0.5)
    tree = FaultTree(
        {"top": ("pand", ["guard", "hazard"])},
        {"guard": E([0.05]), "hazard": hazard},
    )
    with pytest.raises(NotImplementedError, match="life of event 'guard'"):
        tree.point_unavailability(1.0)
    rates = {
        **{(0, 1): 0.05, (0, 2): 0.2, (2, 0): 0.5, (1, 3): 0.2, (3, 1): 0.5},
        **{(2, 4): 0.05, (4, 1): 0.5},
    }
    size, times = 20_000, np.array([2.0, 10.0, 50.0])
    within(
        tree.top_event_probability(
            times, method="simulate", mc_samples=size, seed=7
        ),
        followed(rates, 0, times)[:, 3],
        size,
    )


def test_a_failure_found_by_a_test():
    """A guard whose failures are found, and put right at once, by a test
    every 100: out late in an interval, and never just after a test."""
    guard = {
        "reliability": E([0.002]),
        "repairability": "instant",
        "inspection": {"interval": 100.0},
    }
    tree = FaultTree(
        {"top": ("pand", ["guard", "always"])}, {"guard": guard, "always": 0.0}
    )
    with pytest.raises(NotImplementedError, match="tests at given times"):
        tree.point_unavailability(1.0)
    known = FaultTree(
        {"top": ("pand", ["always", "guard"])},
        {"guard": guard, "always": 1.0},
    )
    size = 20_000
    within(
        known.top_event_probability(
            [99.0, 101.0, 199.0], method="simulate", mc_samples=size, seed=1
        ),
        -np.expm1(-0.002 * np.array([99.0, 1.0, 99.0])),
        size,
    )


def test_a_run_is_reproducible_and_its_batches_one():
    tree = FaultTree(
        {"top": ("spare", ["a", "b"])}, dict.fromkeys("ab", unit(0.2, 0.5))
    )
    one, again = (
        tree.availability(50.0, mc_samples=9_000, seed=3) for _ in range(2)
    )
    np.testing.assert_array_equal(one.uptimes, again.uptimes)
    # More histories go on from the same ones, past a batch's end.
    more = tree.availability(50.0, mc_samples=8_200, seed=3)
    np.testing.assert_array_equal(more.uptimes, one.uptimes[:8_200])
    other = tree.availability(50.0, mc_samples=9_000, seed=4)
    assert not np.array_equal(one.uptimes, other.uptimes)


# -- Markov components as events ------------------------------------------


def test_a_markov_component_is_an_event():
    """Wearing, it is put right or fails: down a share of the time that is
    its chain's, whichever way it is given."""
    wear, fails, mend, repair = 0.02, 0.1, 0.05, 0.4
    pump = MarkovComponent(
        ["new", "worn", "failed"],
        {
            ("new", "worn"): wear,
            ("worn", "new"): mend,
            ("worn", "failed"): fails,
            ("failed", "new"): repair,
        },
        up=["new", "worn"],
    )
    weights = [1.0, wear / (mend + fails)]
    weights.append(fails * weights[1] / repair)
    share = weights[2] / sum(weights)
    for event in (pump, {"reliability": pump}):
        tree = FaultTree(
            {"top": ("and", ["pump", "valve"])},
            {"pump": event, "valve": unit(0.1, 0.3)},
        )
        assert tree.is_repairable
        assert tree.mean_unavailability() == pytest.approx(share / 4)
        rates = {(0, 1): wear, (1, 0): mend, (1, 2): fails, (2, 0): repair}
        q = 0.25 * -np.expm1(-0.4 * T)
        np.testing.assert_allclose(
            tree.point_unavailability(T), followed(rates, 0, T)[:, 2] * q, 1e-9
        )
        again = FaultTree.from_dict(tree.to_dict())
        np.testing.assert_array_equal(
            again.point_unavailability(T), tree.point_unavailability(T)
        )


# -- what is refused, the routes and the saved form -----------------------


def test_what_a_dynamic_tree_of_repaired_events_refuses():
    gates = {"top": ("or", ["order", "c"]), "order": ("pand", ["a", "b"])}
    events = {e: unit(0.1, 1.0) for e in "abc"}
    tree = FaultTree(gates, events)
    routes = tree.analysis_routes()
    for name, route in (
        ("point_unavailability", "numerical"),
        ("mean_unavailability", "numerical"),
        ("system_failure_frequency", "exact"),
    ):
        assert routes[name].route == route
        assert "'order' are followed together" in routes[name].reason
    assert routes["availability"].route == "simulated"
    for name in (
        "birnbaum_importance",
        "ranked_cut_sets",
        "mean",
        "sf",
        "random",
        "conditional_probabilities",
    ):
        assert routes[name].route == "refused", name
        with pytest.raises(NotImplementedError) as error:
            method = getattr(tree, name)
            method(*{"sf": (1.0,), "random": (5,)}.get(name, ()))
        assert str(error.value) == routes[name].reason
    for name in ("to_rbd", "to_repairable_rbd", "minimal_cut_sets", "levers"):
        with pytest.raises(NotImplementedError, match="mean_unavailability"):
            getattr(tree, name)()
    worn = {
        "reliability": surv.Weibull.from_params([10.0, 2.0]),
        "repairability": E([1.0]),
    }
    other = FaultTree(gates, {**events, "a": worn})
    with pytest.raises(
        NotImplementedError,
        match="the life of event 'a' is not one.*method='simulate'",
    ):
        other.point_unavailability(1.0)
    # An event outside the dynamic gate may have any life.
    assert (
        FaultTree(gates, {**events, "c": worn}).point_unavailability(5.0) > 0
    )
    slow = {"reliability": E([0.1]), "repairability": FIXED(1.0)}
    with pytest.raises(NotImplementedError, match="repair times of event 'b'"):
        FaultTree(gates, {**events, "b": slow}).mean_unavailability()


def test_what_a_dynamic_gate_does_not_take():
    a, b = unit(0.1, 1.0), unit(0.2, 1.0)
    pump = MarkovComponent(
        ["up", "down"], {("up", "down"): 0.1, ("down", "up"): 1.0}, up=["up"]
    )
    tree = FaultTree({"top": ("pand", ["a", "b"])}, {"a": a, "b": pump})
    for ask in (
        lambda: tree.point_unavailability(1.0),
        lambda: tree.availability(10.0),
    ):
        with pytest.raises(NotImplementedError, match="is a Markov component"):
            ask()
    tests = {"interval": 10.0}
    tested = FaultTree(
        {"top": ("spare", ["a", "b"])},
        {"a": a, "b": {**b, "inspection": tests}},
    )
    with pytest.raises(NotImplementedError, match="unit of a SPARE gate"):
        tested.top_event_probability(5.0, method="simulate")
    long = FaultTree(
        {"top": ("pand", ["a", "b"])},
        {"a": a, "b": {**b, "inspection": {**tests, "duration": 1.0}}},
    )
    with pytest.raises(NotImplementedError, match="take time"):
        long.availability(5.0)
    with pytest.raises(NotImplementedError, match="NOT gate over an order"):
        FaultTree(
            {"top": ("and", ["x", "g"]), "x": ("not", ["a"])}
            | {"g": ("pand", ["a", "b"])},
            {"a": a, "b": b},
        )


def test_what_repair_crews_take():
    tree = {"top": ("and", ["a", "b"])}
    a, b = unit(0.1, 1.0), unit(0.2, 1.0)
    with pytest.raises(ValueError, match="this tree has none"):
        FaultTree(tree, {"a": 0.1, "b": 0.2}, repair_crews=1)
    for wrong in (0, 1.5, True, "one"):
        with pytest.raises(ValueError, match="repair_crews"):
            FaultTree(tree, {"a": a, "b": b}, repair_crews=wrong)
    with pytest.raises(ValueError, match="priority"):
        FaultTree(tree, {"a": {**a, "priority": "high"}, "b": b})
    alone = FaultTree(tree, {"a": a, "b": b}, repair_crews=1)
    with pytest.raises(NotImplementedError, match="repair_crews"):
        alone.to_open_psa()
    with pytest.raises(Refused, match="component specs"):
        FaultTree(tree, {"a": 0.1, "b": 0.2}).availability(10.0)
    for wrong in (0.0, -1.0, math.inf, "year"):
        with pytest.raises(ValueError, match="t_simulation"):
            alone.availability(wrong)
    with pytest.raises(ValueError, match="mc_samples"):
        alone.availability(10.0, mc_samples=0)


def test_a_tree_with_too_many_states_says_so():
    names = [f"e{i}" for i in range(11)]
    tree = FaultTree(
        {"top": ("pand", names)}, dict.fromkeys(names, unit(0.1, 1.0))
    )
    with pytest.raises(NotImplementedError, match="more than 15,000 states"):
        tree.mean_unavailability()
    assert tree.availability(5.0, mc_samples=10, seed=1).n_simulations == 10


@pytest.mark.parametrize(
    "gates",
    [
        {"top": ("spare", 0.3, ["a", "b"])},
        {"top": ("and", ["a", "b"])},
    ],
)
@pytest.mark.parametrize("crews", [None, 1])
def test_a_tree_with_repairs_saves(gates, crews):
    tree = FaultTree(
        gates,
        {"a": unit(0.1, 1.0), "b": unit(0.2, 0.5, priority=3)},
        repair_crews=crews,
    )
    saved = tree.to_dict()
    # An older release would leave the crews out: it must not read it.
    assert saved.get("version", 1) == (1 if crews is None else 3)
    again = FaultTree.from_json(tree.to_json())
    assert again.repair_crews == crews
    assert again.events["b"]["priority"] == 3
    np.testing.assert_array_equal(
        again.point_unavailability(T), tree.point_unavailability(T)
    )
    np.testing.assert_array_equal(
        again.availability(50.0, mc_samples=20, seed=1).uptimes,
        tree.availability(50.0, mc_samples=20, seed=1).uptimes,
    )


def test_a_tree_without_repairs_is_as_it_was():
    """The same gates over lives: once each, in their order."""
    tree = FaultTree(
        {"top": ("pand", ["a", "b"])}, {"a": E([0.1]), "b": E([0.2])}
    )
    assert not tree.is_repairable
    right = 0.1 / 0.3 - math.exp(-0.2) * (1 - 0.2 / 0.3 * math.exp(-0.1))
    assert tree.ff(1.0) == pytest.approx(right, abs=1e-9)
    with pytest.raises(Refused):
        tree.availability(1.0)
