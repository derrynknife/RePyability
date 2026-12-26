"""The integrals over a window on coarse pieces (#164): ``_quadrature``.

The mission availability and capacity, and the expected events and cost,
are summed over pieces cut where the curves bend and a few steps long of
the finest grid still changing, each halved until its quadrature agrees
with its halves'. They are checked here against the integral summed between
every knot of every curve (as before #164), against closed forms, and for
not depending on how coarse the pieces are; and the pieces for a long
mission on many components against the millions there were. The system's
downtime is worked out as itself, to its own size (#689).
"""

import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import _curves, _quadrature
from repyability.rbd._point_availability import ChainDips
from repyability.tests import catalogue

E = surv.Exponential.from_params
W = surv.Weibull.from_params
L = surv.LogNormal.from_params
X = surv.ExactEventTime.from_params

PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def unit(life, repair, **more):
    return {"reliability": life, "repairability": repair, **more}


def ladder(pairs, seed=0):
    """``pairs`` parallel pairs in series: Weibull lives, lognormal
    repairs."""
    rng = np.random.default_rng(seed)
    edges, components, previous = [], {}, ["s"]
    for i in range(pairs):
        layer = [f"A{i}", f"B{i}"]
        edges += [(p, n) for p in previous for n in layer]
        for n in layer:
            components[n] = unit(
                W([rng.uniform(2000, 20000), rng.uniform(1.2, 3.0)]),
                L([rng.uniform(1.5, 3.5), rng.uniform(0.3, 0.8)]),
            )
        previous = layer
    edges += [(p, "t") for p in previous]
    return RepairableRBD(edges, components)


def systems():
    """One of each kind of curve: plain units (one whose life is known
    exactly), age and block replacement, hidden failures, a standby group
    and a nested RBD."""
    inner = RepairableRBD(
        PARALLEL,
        {
            "a": unit(W([300.0, 2.0]), E([0.2])),
            "b": unit(E([0.004]), E([0.5])),
        },
    )
    return {
        "plain": RepairableRBD(
            PARALLEL,
            {
                "a": unit(W([500.0, 0.8]), L([1.0, 0.5])),
                "b": unit(X([300.0]), E([0.1])),
            },
        ),
        "age and block": RepairableRBD(
            PARALLEL,
            {
                "a": unit(
                    W([400.0, 2.2]),
                    E([0.5]),
                    preventive={"interval": 250.0, "duration": E([1.0])},
                ),
                "b": unit(
                    W([600.0, 1.6]),
                    L([0.5, 0.4]),
                    preventive={
                        "interval": 300.0,
                        "policy": "block",
                        "duration": E([2.0]),
                    },
                ),
            },
        ),
        "tested": RepairableRBD(
            PARALLEL,
            {
                "a": unit(
                    E([0.002]), "instant", inspection={"interval": 100.0}
                ),
                "b": unit(W([500.0, 1.5]), E([0.5])),
            },
        ),
        "standby": RepairableRBD(
            [("s", "g"), ("g", "c"), ("c", "t")],
            {
                "g": unit(E([0.01]), E([0.2]), standby={"units": 2}),
                "c": unit(W([900.0, 1.8]), E([0.25])),
            },
        ),
        "nested": RepairableRBD(
            [("s", "n"), ("n", "z"), ("z", "t")],
            {"n": inner, "z": unit(W([400.0, 1.2]), E([1.0]))},
        ),
    }


def every_knot(rbd, t):
    """The mission availability over ``[0, t]`` summed between every knot
    of every curve (``t`` before the curves settle), as before #164."""
    curves = _curves._availability_curves(rbd, t, set())
    edges = np.unique(
        np.concatenate(
            [[0.0, t]] + [curve.knots(0.0, t) for curve in curves.values()]
        )
    )
    edges = edges[(edges >= 0.0) & (edges <= t)]
    a, b = edges[:-1], edges[1:]
    x, half = _quadrature.points(a, b)
    up = _curves._curves_at(rbd, curves, x, set(), set(), "p")
    return float(_quadrature.summed(up, half).sum()) / t


@pytest.mark.parametrize("name", list(systems()))
def test_the_mission_is_what_summing_between_every_knot_gives(name):
    rbd = systems()[name]
    t = 1500.0
    assert rbd.mission_availability(t) == pytest.approx(
        every_knot(rbd, t), rel=1e-9, abs=1e-12
    )


@pytest.mark.parametrize("name", list(systems()))
def test_the_counts_do_not_depend_on_how_coarse_the_pieces_are(
    name, monkeypatch
):
    rbd = systems()[name]
    t = np.array([400.0, 1500.0])
    coarse = rbd.expected_events(t)
    monkeypatch.setattr(_quadrature, "PIECE_STEPS", 1)
    fine = rbd.expected_events(t)
    for field in ("system_failures", "system_planned_outages"):
        np.testing.assert_allclose(
            getattr(coarse, field), getattr(fine, field), rtol=4e-8, atol=1e-14
        )
    np.testing.assert_allclose(
        coarse.system_downtime, fine.system_downtime, rtol=4e-8
    )


@pytest.mark.parametrize("name", list(systems()))
def test_the_mission_unavailability_is_the_downtime_of_the_window(
    name, monkeypatch
):
    # One integral, worked out twice, on pieces of either's own: neither
    # depends on how coarse they are (it was refined to a grid's step
    # alone, 1.4e-7 of itself off on the plain pair).
    rbd = systems()[name]
    t = np.array([400.0, 1500.0])
    coarse = rbd.mission_unavailability(t)
    np.testing.assert_allclose(
        coarse, rbd.expected_events(t).system_downtime / t, rtol=4e-8
    )
    monkeypatch.setattr(_quadrature, "PIECE_STEPS", 1)
    np.testing.assert_allclose(
        coarse, rbd.mission_unavailability(t), rtol=4e-8
    )


def test_a_tiny_downtime_is_the_window_s_to_its_own_size():
    # Only the unit with a lognormal repair is ever down, and hardly in its
    # first hour: the integral of F(1 - u) sf_R(u) over u in [0, 1], F its
    # life's CDF and sf_R its repair's survival, by mpmath to 40 digits.
    rbd = catalogue.repairable_kinds()["instant_repair_random_cost"]
    exact = 5.6414614590e-10
    downtime = rbd.expected_events(1.0).system_downtime
    # (It was 6e-6 off with the unit's curve read on a line between its
    # grid's points, #677.)
    assert downtime == pytest.approx(exact, rel=1e-9)
    assert rbd.mission_unavailability(1.0) == pytest.approx(downtime, rel=1e-8)


def test_a_rare_downtime_is_not_lost_in_the_uptime_s_rounding():
    # Failures at 1e-13 an hour, repaired in 2 on average: down 2e-13 of the
    # time, and over the window's 1,000 hours the closed form's integral.
    lam, mu, t = 1e-13, 0.5, 1000.0
    unit_ = {"reliability": E([lam]), "repairability": E([mu])}
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": unit_, "b": dict(unit_)},
        downtime_cost_rate=7.0,
    )
    total = lam + mu
    one = lam / total * (t + np.expm1(-total * t) / total)
    events = rbd.expected_events(t)
    assert events.system_downtime == pytest.approx(2.0 * one, rel=1e-8)
    assert rbd.mission_unavailability(t) == pytest.approx(
        2.0 * one / t, rel=1e-8
    )
    cost = rbd.expected_cost(t).by_category["system_downtime"]
    assert cost == 7.0 * events.system_downtime


@pytest.fixture
def pieces(monkeypatch):
    """For each integral worked out, how many pieces it started from and
    how many it was halved into."""
    seen = []
    refined = _quadrature.refined

    def counted(estimate, edges, *args, **kwargs):
        kept, values = refined(estimate, edges, *args, **kwargs)
        seen.append((len(edges) - 1, len(kept) - 1))
        return kept, values

    monkeypatch.setattr(_quadrature, "refined", counted)
    return seen


def test_crews_round_a_nested_rbd_take_few_pieces(pieces):
    # The chain's own unavailability is a sum of small terms: read as one
    # less its availability, halving to its own size followed the rounding
    # of 1 (193,018 pieces for these).
    def valve():
        return unit(E([1e-9]), E([2.0]))

    inner = RepairableRBD(PARALLEL, {"a": valve(), "b": valve()})
    rbd = RepairableRBD(
        [("s", "n"), ("n", "a"), ("a", "b"), ("b", "t")],
        {"n": inner, "a": valve(), "b": valve()},
        repair_crews=1,
    )
    t = 1000.0
    down = rbd.mission_unavailability(t)
    # The two units one after another, each down 1e-9 / 2 of the time once
    # settled; the nested pair's is 1e-19.
    lam, total = 1e-9, 2.0 + 1e-9
    one = lam / total * (t + np.expm1(-total * t) / total)
    assert down == pytest.approx(2.0 * one / t, rel=1e-8)
    assert pieces and max(kept for _, kept in pieces) < 1000


def test_a_group_s_tests_of_any_length_bend_at_the_pieces_ends(
    pieces, monkeypatch
):
    # A common-cause group's tests and repairs that are not exponential are
    # followed at rates constant between knots (#106), where its curve
    # bends: the integral starts from them, and few of its pieces are halved
    # (1,485 pieces of a grid's steps were, into 57,838).
    kind = "common cause, tests and repairs of any length"
    rbd = catalogue.repairable_kinds()[kind]
    t = 500.0
    down = rbd.mission_unavailability(t)
    assert pieces and all(kept < 1.5 * start for start, kept in pieces)
    events = rbd.expected_events(t)
    assert events.system_downtime == pytest.approx(down * t, rel=1e-9)
    monkeypatch.setattr(_quadrature, "TOLERANCE", 1e-11)
    assert rbd.mission_unavailability(t) == pytest.approx(down, rel=1e-9)


def test_a_long_mission_on_many_components_takes_few_pieces(monkeypatch):
    # 40 pairs over ten years: their curves have about 400,000 knots
    # between them, where the integral was summed before #164.
    rbd = ladder(20)
    t = 87600.0
    seen = []
    refined = _quadrature.refined

    def counted(*args, **kwargs):
        edges, values = refined(*args, **kwargs)
        seen.append(len(edges) - 1)
        return edges, values

    monkeypatch.setattr(_quadrature, "refined", counted)
    value = rbd.mission_availability(t)
    curves = _curves._availability_curves(rbd, t, set())
    knots = sum(len(c.knots(0.0, t)) for c in curves.values())
    assert knots > 200_000
    assert seen and seen[0] < 20_000
    assert 0.999 < value < 1.0


def test_one_exponential_unit_is_its_closed_form():
    lam, mu = 0.1, 1.0
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")], {"c": unit(E([lam]), E([mu]))}
    )
    t = np.array([0.5, 10.0, 1000.0])
    total = lam + mu
    up = mu / total * t + lam / total**2 * -np.expm1(-total * t)
    # (The curve itself is good to about 4e-7 soon after the start.)
    np.testing.assert_allclose(rbd.mission_availability(t), up / t, rtol=8e-7)
    np.testing.assert_allclose(rbd.expected_failures(t), lam * up, rtol=8e-7)


def test_the_stieltjes_weights_are_exact_for_a_cubic_against_a_quintic():
    rng = np.random.default_rng(1)
    f = np.polynomial.Polynomial(rng.normal(size=4))
    M = np.polynomial.Polynomial(rng.normal(size=6))
    a = np.array([0.0, 1.5, -2.0])
    b = np.array([1.0, 4.0, -1.75])
    x, _ = _quadrature.points(a, b)
    got = _quadrature.stieltjes(f(x), M(a), M(b), M(x))
    antiderivative = (f * M.deriv()).integ()
    np.testing.assert_allclose(got, antiderivative(b) - antiderivative(a))
    # A constant takes the measure's mass in each piece exactly.
    ones = np.ones_like(x)
    np.testing.assert_allclose(
        _quadrature.stieltjes(ones, M(a), M(b), M(x)), M(b) - M(a)
    )


class _Curve:
    """A curve with breaks and a grid, for the pieces."""

    def __init__(self, breaks, grids):
        self._breaks = np.asarray(breaks, dtype=float)
        self._grids = grids

    def breaks(self, start, stop):
        keep = (self._breaks >= start) & (self._breaks <= stop)
        return self._breaks[keep]

    def grids(self):
        return self._grids


def test_the_pieces_keep_the_breaks_and_follow_the_finest_grid_there():
    fine = _Curve([3.3], [(0.01, 10.0)])  # changes up to 10
    coarse = _Curve([47.0], [(0.5, np.inf)])
    edges, finest = _quadrature.pieces(
        [fine, coarse], np.array([25.0]), 100.0, 10**6
    )
    for t in (0.0, 3.3, 10.0, 25.0, 47.0, 100.0):
        assert np.any(np.isclose(edges, t, rtol=0, atol=1e-12))
    widths = np.diff(edges)
    early = edges[:-1] < 10.0
    assert widths[early].max() <= _quadrature.PIECE_STEPS * 0.01 * (1 + 1e-9)
    assert widths[~early].max() <= _quadrature.PIECE_STEPS * 0.5 * (1 + 1e-9)
    assert widths[~early].min() > _quadrature.PIECE_STEPS * 0.01
    np.testing.assert_array_equal(finest[early], 0.01)
    np.testing.assert_array_equal(finest[~early], 0.5)
    with pytest.raises(_quadrature.TooMany):
        _quadrature.pieces([fine], np.empty(0), 10.0, 100)


def test_a_grid_that_starts_later_is_followed_from_there():
    # A grid of 0.01 between 60 and 70 alone, as a unit's that cannot fail
    # before 60: its ends are pieces' ends, and the pieces are its between
    # them only.
    late = _Curve([], [(0.5, np.inf), (0.01, 70.0, 60.0)])
    edges, finest = _quadrature.pieces([late], np.empty(0), 100.0, 10**6)
    assert 60.0 in edges and 70.0 in edges
    within = (edges[:-1] >= 60.0) & (edges[:-1] < 70.0)
    np.testing.assert_array_equal(finest, np.where(within, 0.01, 0.5))
    assert np.diff(edges)[~within].min() > _quadrature.PIECE_STEPS * 0.01


def test_a_nested_diagram_is_counted_without_its_down_time(monkeypatch):
    # The diagram a nested one is in asks it for its failures at every
    # round of its own integral: working out its down time beside them, to
    # its own size, took 398 rounds of halving for these three units,
    # where the counts take 60.
    rounds = []
    points = _quadrature.points
    monkeypatch.setattr(
        _quadrature, "points", lambda a, b: rounds.append(1) or points(a, b)
    )
    pump = unit(W([9000.0, 2.2]), L([2.5, 0.6]))
    motor = unit(W([30_000.0, 1.4]), L([3.0, 0.5]))
    cooler = unit(W([20_000.0, 1.5]), L([3.0, 0.6]))
    train = RepairableRBD(
        [("s", "p"), ("p", "m"), ("m", "t")], {"p": pump, "m": motor}
    )
    plant = RepairableRBD(
        [("s", "n"), ("n", "c"), ("c", "t")], {"n": train, "c": cooler}
    )
    nested = plant.expected_failures(8760.0)
    assert len(rounds) < 100
    flat = RepairableRBD(
        [("s", "p"), ("p", "m"), ("m", "c"), ("c", "t")],
        {"p": pump, "m": motor, "c": cooler},
    )
    assert nested == pytest.approx(flat.expected_failures(8760.0), rel=1e-12)


def test_refining_finds_a_bend_between_the_breaks():
    # A kink at 0.3 (no break there) in one long piece: halving finds it.
    def estimate(a, b):
        x, half = _quadrature.points(a, b)
        return {"f": _quadrature.summed(np.abs(x - 0.3), half)}

    edges, values = _quadrature.refined(
        estimate, np.array([0.0, 1.0]), np.array([np.inf]), 10**6
    )
    exact = 0.3**2 / 2 + 0.7**2 / 2
    assert values["f"].sum() == pytest.approx(exact, abs=1e-9)
    assert len(edges) > 10
    # ... and for expected events (a rate, relative to its mean), not below
    # a grid's step, within which the counts are no closer.
    edges, values = _quadrature.refined(
        estimate, np.array([0.0, 1.0]), np.array([0.2]), 10**6, counts={"f"}
    )
    assert np.diff(edges).min() >= 0.1

    # An unavailability is found to its own size, however short its pieces.
    def tiny(a, b):
        return {"f": 1e-12 * estimate(a, b)["f"]}

    edges, values = _quadrature.refined(
        tiny, np.array([0.0, 1.0]), np.array([0.2]), 10**6, relative={"f"}
    )
    assert values["f"].sum() == pytest.approx(1e-12 * exact, rel=1e-8)


def test_pieces_are_halved_no_further_than_a_probability_s_digits():
    # The chance that a unit of 300 h fails within a time as short as this is
    # a difference, known to some 1e-17: halves never agree more closely, and
    # were halved again without end.
    life = W([1100.0, 1.5])
    failed, left = float(life.ff(300.0)), float(life.sf(300.0))

    def tiny(a, b):
        x, half = _quadrature.points(a, b)
        soon = (life.ff(300.0 + x) - failed) / left
        return {"f": _quadrature.summed(soon, half)}

    end = 1e-5
    edges = np.linspace(0.0, end, 129)
    edges, values = _quadrature.refined(
        tiny, edges, np.full(128, end / 1024.0), 10**4, relative={"f"}
    )
    right = 0.5 * float(life.hf(300.0)) * end**2
    assert values["f"].sum() == pytest.approx(right, rel=1e-6)

    unit = {"reliability": life, "repairability": E([0.05])}
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    events = rbd.expected_events(end, state={"a": NodeState(age=300.0)})
    assert events.system_downtime == pytest.approx(right, rel=1e-6)


def test_the_chained_maintenance_counts_do_not_dip():
    # The sums of the maintenance times of the units that each reach their
    # age: an exponential time's density jumps at 0, where their running
    # sums, and the cubic between them, once undershot below 0, and the
    # counts dipped by 1e-4 (#164). The cubic may still wiggle by its own
    # accuracy.
    chain = ChainDips(200.0, 0.6, E([1.0]).sf, [0.0, 1.0, 5.0, 20.0, 40.0], 3)
    for total in [chain.sum_of(n, 0).by for n in range(1, 5)]:
        cdf = total.at(np.linspace(0.0, total.end, 20001))
        assert cdf.min() >= 0.0 and cdf.max() <= 1.0
    x = np.linspace(380.0, 660.0, 20001)
    counts = chain.maintenance.before(x)
    assert np.diff(counts).min() > -1e-6


@pytest.mark.parametrize("threshold", [0.0, 300.0])
@pytest.mark.parametrize("end", [0.99, 20.0, 400.0, 990.0])
def test_two_units_that_fail_without_bound_as_they_start(end, threshold):
    # Neither unit's repair is over by the end, so the pair in parallel
    # fails where both have: at a rate with no bound at the start, in which
    # one unit's failures and its chance of being down rise together. (By a
    # last digit past 300 both have failed with a chance of 1.5e-4.)
    lives = {
        name: surv.Gamma.from_params([0.111, 0.111 / mean], gamma=threshold)
        for name, mean in (("a", 1000.0), ("b", 3000.0))
    }
    repair = surv.ExactEventTime.from_params(1000.0)
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {
            name: {"reliability": life, "repairability": repair}
            for name, life in lives.items()
        },
    )
    right = float(lives["a"].ff(end) * lives["b"].ff(end))
    assert rbd.expected_events(end).system_failures == pytest.approx(
        right, rel=2e-4 if threshold else 2e-5
    )


def test_pieces_shorter_than_the_last_digit_of_a_time():
    """A unit that may be dead on arrival, replaced at an age and upgraded to
    one just as uncertain, has breaks closer together than its steps, and
    steps shorter than the last digit of the time: a piece of no length is
    none, and numpy has nothing to say."""
    life = {"at": 300.0, "reliability": W([900.0, 2.0], f0=0.15)}
    kept = {"policy": "age", "interval": 200.0, "duration": X([2.0])}
    plant = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": unit(
                W([500.0, 1.5], f0=0.15),
                E([0.5]),
                preventive=kept,
                upgrade=life,
            )
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = plant.expected_events([90.0, 700.0])
    # (Up to the first replacement: the failures of one unit after another.)
    failures = found.node_failures["a"]
    apart = plant.expected_events([90.0]).node_failures["a"]
    assert failures[0] == pytest.approx(apart[0], rel=1e-9)
    down = found.node_planned_downtime["a"]
    assert down[0] == pytest.approx(0.0, abs=1e-10)
    assert 0.0 < down[1] < 2.0 * 4
    edges, finest = _quadrature.pieces(
        [_Curve([], [(1e-15, np.inf, 1.0)])], np.empty(0), 1.0 + 1e-14, 10**6
    )
    assert np.all(np.diff(edges) > 0.0) and len(finest) == len(edges) - 1
