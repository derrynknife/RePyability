"""What the costly evaluations cost (#229), with the same values.

- An MTTF integrates the survival function on a few pieces a decade, by
  the Gauss-Kronrod (7, 15) rule, and doubles into the tail only until the
  curve is 0: a few hundred evaluations, where thousands made a large
  network's ``mean()`` take minutes.
- A network whose decision diagram is refused is refused at once after.
- The decision diagrams' computed table starts again past a limit, and a
  cofactor leaves the nodes after its variable alone: Fussell-Vesely's
  closures over a meshed core take half the memory.
- A common-cause group's chain keeps ``exp(G dt)`` for the steps it takes
  again, and a plan keeps its groups' tables for its other long-run
  values: an interval search's evaluations are ten times faster.
- A tested unit's walk convolves directly or by FFT without scipy's
  choosing each time.
- A slope in a lever of a component outside a common-cause group takes the
  group's states as the diagram has worked them out, and the curve of a
  component replaced on a calendar is made once for its cycle.
- Of interval plans as good, the search keeps the first it tried, and of
  plans that cost the same the most available, whatever the last bits of
  their values: identical members' plans no longer turn on them.
- An analysis over time that moves one lever at a time, or draws some
  components' models, builds the curve of each unit it leaves as it is
  once, not for every diagram it rebuilds: the same values.
- An NPV works out its costs from new at a set of times once for all the
  rates it discounts them at, and a unit's curve its counts and downtime
  at a time off its grid's points once, however often it is asked
  (#697): the same values.
- The Barlow-Proschan importance of a diagram asks its lives for some
  thousands of values, whatever their shapes and however many times it is
  asked by.
"""

import contextlib
import json
import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.signal import convolve, correlate
from scipy.stats import uniform

from repyability import MGL, CCFGroup, Network, NonRepairableRBD, RepairableRBD
from repyability import network as network_module
from repyability.rbd import (
    _ccf_chain,
    _ccf_groups,
    _curves,
    _hidden_tests,
    _intervals,
    _long_run,
    _ordered_bdd,
    _point_availability,
    _windows,
    repairable_rbd,
)
from repyability.rbd._mean_lifetime import (
    mean_lifetime,
    model_kinks,
    model_knots,
)
from repyability.rbd.results import plain
from repyability.tests.catalogue import repairable_kinds
from repyability.utils.own_models import own

E, W = surv.Exponential.from_params, surv.Weibull.from_params
_DISCOUNTED_COST = _windows._discounted_cost
LN = surv.LogNormal.from_params


def counted(sf):
    """``sf``, and the number of times it has been evaluated at."""
    points = []

    def f(t):
        points.append(np.size(t))
        return sf(t)

    return f, points


CURVES = [
    # (name, survival function, models for the knots, exact mean)
    (
        "two series pairs in parallel",
        lambda t: 1 - (1 - np.exp(-0.1 * np.asarray(t)) ** 2) ** 2,
        [E([0.1])],
        7.5,
    ),
    ("weibull, beta 0.5", W([100.0, 0.5]).sf, [W([100.0, 0.5])], 200.0),
    (
        "weibull, beta 3",
        W([100.0, 3.0]).sf,
        [W([100.0, 3.0])],
        100 * math.gamma(1 + 1 / 3),
    ),
    (
        "weibull, beta 50",
        W([100.0, 50.0]).sf,
        [W([100.0, 50.0])],
        100 * math.gamma(1 + 1 / 50),
    ),
    (
        "weibull with an offset",
        W([100.0, 2.0], gamma=50.0).sf,
        [W([100.0, 2.0], gamma=50.0)],
        50 + 100 * math.gamma(1.5),
    ),
    (
        "lognormal, sigma 2",
        surv.LogNormal.from_params([3.0, 2.0]).sf,
        [surv.LogNormal.from_params([3.0, 2.0])],
        math.exp(5.0),
    ),
]


@pytest.mark.parametrize("name, sf, models, exact", CURVES)
def test_a_mean_in_a_few_hundred_points(name, sf, models, exact):
    f, points = counted(sf)
    mean = mean_lifetime(
        f, [model_knots(m) for m in models], [model_kinks(m) for m in models]
    )
    assert mean == pytest.approx(exact, rel=1e-12)
    assert sum(points) < 1200


def test_many_different_models_take_no_more():
    # Twenty distinct Weibulls in series: their knots made 63,100 points.
    models = [W([100.0 + 10 * i, 1.5 + 0.1 * i]) for i in range(20)]
    rbd = NonRepairableRBD(
        [("s", "n0")]
        + [(f"n{i}", f"n{i + 1}") for i in range(19)]
        + [("n19", "t")],
        {f"n{i}": m for i, m in enumerate(models)},
    )
    sf, points = counted(rbd.sf)
    rbd.sf = sf
    mean = rbd.mean()
    exact, _ = quad(
        lambda t: np.prod([m.sf(t) for m in models]),
        0,
        np.inf,
        epsabs=0,
        epsrel=1e-13,
        limit=500,
    )
    assert mean == pytest.approx(exact, rel=1e-11)
    assert sum(points) < 1200


def test_a_numerical_curve_s_grid_starts_pieces():
    from repyability import StandbyModel

    unit = W([100.0, 2.0])
    standby = StandbyModel([unit, unit], k=1)
    assert model_kinks(standby).size > 10  # its table's cells
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": standby})
    assert rbd.mean() == pytest.approx(2 * 100 * math.gamma(1.5), rel=1e-6)


def test_a_life_that_never_ends_has_no_mean():
    def sf(t):
        return 0.1 + 0.9 * np.exp(-np.asarray(t) / 10.0)

    assert mean_lifetime(sf, [], []) == np.inf


def grid(k, rate=0.1):
    links = {}
    for i in range(k):
        for j in range(k):
            if i + 1 < k:
                links[f"h{i}_{j}"] = ((i, j), (i + 1, j), E([rate]))
            if j + 1 < k:
                links[f"v{i}_{j}"] = ((i, j), (i, j + 1), E([rate]))
    return Network(links, source=(0, 0), target=(k - 1, k - 1))


def test_a_network_mean_against_its_simulation():
    net = grid(4)
    exact = net.mean()
    simulated = net.mean(method="simulate", mc_samples=40_000, seed=3)
    lives = net.random(40_000, seed=3)
    error = np.std(lives) / np.sqrt(len(lives))
    assert abs(exact - simulated) < 4 * error


def test_a_refused_network_is_refused_at_once_after(monkeypatch):
    monkeypatch.setattr(network_module, "MAX_STATES", 50)
    built = []
    real = network_module._frontier_plan

    def counting(*args, **kwargs):
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(network_module, "_frontier_plan", counting)
    net = grid(5)
    messages = set()
    for call in (net.sf, net.birnbaum_importance, net.sf):
        with pytest.raises(NotImplementedError) as refused:
            call(1.0)
        messages.add(str(refused.value))
    with pytest.raises(NotImplementedError):
        net.mean()
    assert built == [1]
    assert len(messages) == 1


def meshed():
    """A geometric mesh of 50 nodes: 17,349 minimal cut sets."""
    rng = np.random.default_rng(3)
    points = rng.random((50, 2))
    points = points[np.argsort(points[:, 0])]
    names = [f"n{i}" for i in range(50)]
    edges = set()
    for i in range(50):
        later = np.arange(i + 1, 50)
        if not later.size:
            continue
        distance = np.linalg.norm(points[later] - points[i], axis=1)
        for j in later[np.argsort(distance)[:4]]:
            edges.add((names[i], names[j]))
    edges = sorted(edges)
    edges += [("s", names[k]) for k in range(3)]
    edges += [(names[-1 - k], "t") for k in range(3)]
    return NonRepairableRBD(
        edges, {n: E([0.01 * (1 + (i % 5))]) for i, n in enumerate(names)}
    )


def test_a_small_computed_table_gives_the_same_importances(monkeypatch):
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("a", "d")]
        + [("b", "d"), ("c", "t"), ("d", "t"), ("a", "e"), ("e", "t")],
        {n: E([0.01 * (i + 1)]) for i, n in enumerate("abcde")},
    )
    expected = rbd.fussell_vesely(30.0)
    monkeypatch.setattr(_ordered_bdd, "COMPUTED_LIMIT", 4)
    again = NonRepairableRBD(rbd._init_args["edges"], rbd.reliabilities)
    got = again.fussell_vesely(30.0)
    for node in expected:
        assert got[node] == pytest.approx(expected[node], rel=1e-13)


def test_fussell_vesely_on_a_mesh_agrees_with_its_cut_sets():
    rbd = meshed()
    fv = rbd.fussell_vesely(10.0)
    rare = rbd.fussell_vesely(10.0, method="rare_event")
    for node in fv:
        # The union is below the sum of its sets' probabilities.
        assert 0.0 <= fv[node] <= rare[node] * (1 + 1e-9)


def two_out_of_three():
    def unit():
        return {
            "reliability": E([1e-5]),
            "repairability": E([1 / 8.0]),
            "inspection": {"interval": 8760.0, "cost": 100.0},
            "repair_cost": 1000.0,
        }

    return RepairableRBD(
        [("s", n) for n in "abc"] + [(n, "t") for n in "abc"],
        {n: unit() for n in "abc"},
        k={"t": 2},
        ccf_groups=[CCFGroup(list("abc"), MGL(0.1, 0.3, basis="rate"))],
        downtime_cost_rate=10.0,
    )


def test_a_chain_s_kept_steps_give_what_its_series_gives(monkeypatch):
    rbd = two_out_of_three()
    group = rbd.ccf_groups[0]
    times, _ = _long_run._long_run_grid(rbd)
    kept = _ccf_groups._group_states(rbd, group, times).probabilities

    def stepped(chain, v, whole, step, rates):
        """A chain's whole steps, each one's series summed for the vector
        alone."""
        for _ in range(whole):
            v = _ccf_chain._series(v, step, np.array([chain.at_once]))[0]
        return v

    monkeypatch.setattr(_ccf_chain._Hidden, "_on", stepped)
    again = _ccf_groups._group_states(rbd, group, times).probabilities
    np.testing.assert_allclose(kept, again, rtol=1e-11, atol=1e-15)


def test_a_plan_keeps_its_groups_tables_and_its_copies_do_not():
    rbd = two_out_of_three()
    plan = _intervals._with_intervals(rbd, inspection={"a": 4380.0})
    cost = plan.expected_cost_rate()
    assert plan._cache.ccf_tables is not None
    availability = plan.mean_availability()
    other = _intervals._with_intervals(plan, inspection={"b": 26280.0})
    assert other._cache.ccf_tables is None
    fresh = RepairableRBD(**{**rbd._init_args}).with_intervals({"a": 4380.0})
    assert cost == pytest.approx(fresh.expected_cost_rate(), rel=1e-12)
    assert availability == pytest.approx(fresh.mean_availability(), rel=1e-12)
    assert other.mean_availability() != pytest.approx(availability, rel=1e-6)


def test_a_lever_of_another_component_leaves_a_group_s_states_as_they_are(
    monkeypatch,
):
    group = two_out_of_three()
    args = {**group._init_args}
    args["edges"] = [("s", "d")] + [
        ("d" if u == "s" else u, v) for u, v in args["edges"]
    ]
    pump = {"reliability": E([1e-3]), "repairability": E([0.1])}
    args["components"] = {**args["components"], "d": pump}
    rbd = RepairableRBD(**args)
    worked_out = []
    states = _ccf_groups._group_states
    monkeypatch.setattr(
        _ccf_groups,
        "_group_states",
        lambda *a, **k: worked_out.append(1) or states(*a, **k),
    )
    slopes = rbd.parameter_sensitivity()
    assert worked_out
    worked_out.clear()
    lever = {("d", "reliability.failure_rate"): 1.0}
    alone = rbd.parameter_sensitivity(unit_costs=lever)
    assert not worked_out  # the diagram's own are kept
    slope = alone["d"]["reliability.failure_rate"]
    assert slope == slopes["d"]["reliability.failure_rate"]
    # In series with the group: A (1 / (1 + l / m)), l its rate.
    works = rbd.mean_availability()
    assert slope == pytest.approx(-works / (0.1 + 1e-3), rel=1e-6)


def test_a_settled_curve_is_made_once_for_its_cycle():
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Weibull.from_params([500, 1.5]),
                "repairability": E([0.5]),
                "preventive": {
                    "interval": 300.0,
                    "policy": "block",
                    "duration": E([1.0]),
                },
            }
        },
    )
    curve = _long_run._settled_curve(rbd, "a")
    assert _long_run._settled_curve(rbd, "a") is curve
    times = np.linspace(0.0, 300.0, 50, endpoint=False)
    up, down = _long_run._states_at(rbd, times)
    np.testing.assert_array_equal(down["a"], curve.down_at(times))
    np.testing.assert_array_equal(up["a"], curve.at(times))


@pytest.mark.parametrize("n, m", [(3, 9), (64, 500), (65, 500), (400, 900)])
def test_the_walk_s_convolutions_are_scipy_s(n, m):
    rng = np.random.default_rng(n + m)
    a, b = rng.random(n), rng.random(m)
    np.testing.assert_allclose(
        _hidden_tests._convolve(a, b), convolve(a, b), rtol=1e-12, atol=1e-13
    )
    long, short = (a, b) if n >= m else (b, a)
    np.testing.assert_allclose(
        _hidden_tests._correlate(long, short),
        correlate(long, short, mode="valid"),
        rtol=1e-12,
        atol=1e-13,
    )


@pytest.fixture(params=["every combination", "local search"])
def search(request, monkeypatch):
    if request.param == "local search":
        monkeypatch.setattr(_intervals, "_MAX_COMBINATIONS", 1)

    def choose(options, evaluate, **target):
        return _intervals._choose_from(
            list(options),
            options,
            evaluate,
            target.get("min_availability"),
            target.get("max_cost_rate"),
        )

    return choose


def test_identical_members_plans_do_not_turn_on_their_last_bits(search):
    # Two identical members, one tested at 1 and the other at 2 the best:
    # the two ways round cost the same but for the last bits.
    def evaluate_with(noise):
        def evaluate(intervals):
            a, b = intervals["a"], intervals["b"]
            cost = {2.0: 2.0, 3.0: 1.0, 4.0: 3.0}[a + b]
            return cost * (1 + noise * (a > b)), 0.99

        return evaluate

    options = {"a": [1.0, 2.0], "b": [1.0, 2.0]}
    chosen = [
        search(options, evaluate_with(noise)) for noise in (1e-15, 0.0, -1e-15)
    ]
    assert chosen[0] == chosen[1] == chosen[2]
    assert sorted(chosen[0].values()) == [1.0, 2.0]


@pytest.mark.parametrize("noise", [1e-15, 0.0, -1e-15])
def test_of_plans_that_cost_the_same_the_most_available(search, noise):
    def evaluate(intervals):
        if intervals["a"] == 1.0:
            return 5.0 * (1 + noise), 0.90
        return 5.0, 0.95

    assert search({"a": [1.0, 2.0]}, evaluate) == {"a": 2.0}
    # With a cost cap, the least unavailable, then the cheapest.
    capped = search({"a": [1.0, 2.0]}, evaluate, max_cost_rate=6.0)
    assert capped == {"a": 2.0}


def test_plans_apart_by_more_than_their_last_bits_are_not_as_good(search):
    def evaluate(intervals):
        return 5.0 * (1 + 1e-9 * intervals["a"]), 0.95

    assert search({"a": [2.0, 1.0]}, evaluate) == {"a": 1.0}


def three_units() -> RepairableRBD:
    """Two units in parallel and a third in series, no two alike."""
    return RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {
            node: {
                "reliability": W([100.0 + 20.0 * i, 1.6]),
                "repairability": LN([0.5 + 0.1 * i, 0.6]),
            }
            for i, node in enumerate("abc")
        },
    )


#: Analyses over time that rebuild the diagram, and the curves each
#: builds: the diagram's three, and one for each value a lever is moved
#: to (four levers a unit, each moved two ways, and for a slope at two
#: steps, the least that can agree: ``_slopes.settled_slope``).
LEVER_ANALYSES = {
    "tornado(x)": (lambda r: r.tornado(x=30.0), 3 + 2 * 12),
    "tornado(window)": (lambda r: r.tornado(window=30.0), 3 + 2 * 12),
    "parameter_sensitivity(x)": (
        lambda r: r.parameter_sensitivity(x=30.0),
        3 + 2 * 2 * 12,
    ),
    "importances(x)": (lambda r: r.importances(x=30.0), 3),
    "point_availability_uncertainty": (
        lambda r: r.point_availability_uncertainty(
            30.0, {"a": {"alpha": uniform(90.0, 20.0)}}, n_draws=5, seed=1
        ),
        3 + 5,
    ),
}


@pytest.mark.parametrize("name", LEVER_ANALYSES)
def test_a_unit_left_as_it_is_has_its_curve_built_once(name, monkeypatch):
    call, curves = LEVER_ANALYSES[name]
    built = []
    build = _curves._node_curve

    def counted_curve(rbd, node, *args):
        built.append(node)
        return build(rbd, node, *args)

    monkeypatch.setattr(_curves, "_node_curve", counted_curve)
    kept = plain(call(three_units()))
    assert len(built) == curves
    # Each curve built for every diagram that asks for it: the same
    # values, to the last bit.
    built.clear()
    monkeypatch.setattr(
        RepairableRBD,
        "_keeping_curves",
        contextlib.contextmanager(lambda self: (yield)),
    )
    apart = plain(call(three_units()))
    assert len(built) > curves
    assert kept == apart


def test_a_repair_s_time_is_worked_out_once_for_every_lever_of_the_life(
    monkeypatch,
):
    # The life's levers moved leave the repair the model it was: its chances
    # at the grids' points and over their cells are worked out for the first
    # curve (and for the repair's own levers), and kept for the call alone.
    repair = surv.Gamma.from_params([2.5, 0.4])
    asked = []
    lasting = _curves._lasting

    def counted(model, x):
        if model is own(repair):
            asked.append(np.size(x))
        return lasting(model, x)

    def moved():
        asked.clear()
        rbd = RepairableRBD(
            [("s", "pump"), ("pump", "t")],
            {
                "pump": {
                    "reliability": surv.Weibull.from_params([90.0, 1.8]),
                    "repairability": repair,
                }
            },
        )
        before = sum(asked)
        slopes = rbd.parameter_sensitivity(x=40.0)
        return plain(slopes), sum(asked) - before

    monkeypatch.setattr(_curves, "_lasting", counted)
    kept, points = moved()
    # Nothing is kept from one call to the next, or once it is over.
    assert _point_availability._TIMES.get() is None
    assert moved() == (kept, points)
    monkeypatch.setattr(
        repairable_rbd, "keeping_times", contextlib.nullcontext
    )
    apart, every = moved()
    assert kept == apart
    assert points < 0.35 * every


def _as_json(call, rbd) -> str:
    """``call(rbd)``'s result as JSON (so that a NaN equals itself), or
    the kind of its refusal."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return json.dumps(plain(call(rbd)), sort_keys=True, default=repr)
        except (NotImplementedError, ValueError) as refusal:
            return type(refusal).__name__


@pytest.mark.parametrize("kind", sorted(repairable_kinds()))
def test_every_diagram_s_tornado_over_time_is_the_same_kept(kind, monkeypatch):
    # A kept curve stands for the rebuilt diagram's only where the unit
    # is plain in both (``_curves._plain_unit``) with the same models:
    # on every kind of diagram, whatever its options, the tornado at a
    # time is the one found with every curve built apart, to the last
    # bit (or refused both ways).
    rbd = repairable_kinds()[kind]

    def call(diagram):
        return diagram.tornado(x=100.0)

    kept = _as_json(call, rbd)
    monkeypatch.setattr(
        RepairableRBD,
        "_keeping_curves",
        contextlib.contextmanager(lambda self: (yield)),
    )
    assert kept == _as_json(call, rbd)


def test_a_diagram_handed_back_keeps_no_curve():
    # Only the diagrams an analysis rebuilds for itself are handed its
    # curves: one built for the caller has none.
    rbd = three_units()
    lever = rbd.levers()[0]
    assert rbd.with_levers({lever: lever.value})._curve_keep is None
    rbd.tornado(x=30.0)
    assert rbd._curve_keep is None


def test_a_copy_changed_keeps_no_curve():
    # A diagram's copy with some of it changed (an interval, say) is
    # given none of the curves kept: they are the diagram's own.
    rbd = three_units()
    with rbd._keeping_curves():
        rbd.point_availability(30.0)
        assert rbd._curve_keep
        assert rbd._shallow_copy()._curve_keep is None
    assert rbd._curve_keep is None


def test_a_curve_reads_a_time_off_its_grid_s_points_from_its_cell_alone():
    # A valuation asks one unit's curve for its counts and downtime at
    # hundreds of times off the grid's points, and at the same ones again
    # at each of its rates (#697): each is read from its own cell, not
    # summed over the grid. The counts take no more of the life than the
    # first unit's CDF at each time; the downtime, that CDF at 4 points on
    # each piece between the times, their cells' starts and the life's
    # quantiles, and none of the repair time's. Asked again, they are the
    # same to the last bit.
    rbd = RepairableRBD(
        [("s", "p"), ("p", "t")],
        {
            "p": {
                "reliability": W([100.0, 2.5]),
                "repairability": W([6.0, 1.5]),
            }
        },
    )
    curve = _curves._availability_curves(
        rbd, 300.0, set(), counts=True, state=_curves._states(rbd, None, set())
    )["p"]
    h = float(curve.times[1])
    x = curve.times[np.searchsorted(curve.times, [50.0, 150.0, 250.0])]
    x = x + 0.3 * h
    assert curve.early is None or x.min() > curve.early.times[-1]
    events = curve.unit_events
    events.fail_cdf, asked = counted(events.fail_cdf)
    events.first_later, asked_later = counted(events.first_later)
    first = curve.events(np.concatenate([x, x[:1]]))["failures"]
    again = curve.events(x[::-1])["failures"]
    assert asked == [4, 3] and asked_later == [0, 0]
    np.testing.assert_array_equal(again, first[2::-1])
    assert first[3] == first[0]

    down = curve.downtime(np.concatenate([x, x[:1]]))
    assert down[3] == down[0]
    first_unit, later_units = curve.terms
    cdf, asked = counted(first_unit.cdf)
    sf, asked_of_repair = counted(first_unit.sf)
    curve.terms = [
        first_unit._replace(cdf=cdf, sf=sf),
        later_units._replace(sf=sf),
    ]
    np.testing.assert_array_equal(curve.downtime(x[::-1]), down[2::-1])
    pieces = 2 * len(x) + len(first_unit.cdf_splits)
    assert sum(asked) <= 4 * pieces < len(curve.times)
    assert not asked_of_repair


def test_an_npv_works_out_its_costs_at_a_set_of_times_once(monkeypatch):
    # Each rate the costs are discounted at (the rate less each stream's
    # growth, and less none) asks for the costs from new at the same
    # times (#697): each set of times is worked out once, for all of
    # them, with the same values to the last bit.
    rbd = RepairableRBD(
        [("s", "p"), ("p", "t")],
        {
            "p": {
                "reliability": W([100.0, 2.5]),
                "repairability": W([6.0, 1.5]),
                "repair_cost": 30.0,
                "downtime_cost": 1.0,
            }
        },
    )
    kwargs = dict(
        discount_rate=0.05,
        value_rate=3.0,
        periods=[150.0, 300.0],
        escalation={"value": 1e-3, "repair": 3e-3},
    )
    asked = []
    own_cost = _windows._own_cost

    def counted_cost(rbd, t, *args, **options):
        if options.get("discount_rate") == 0.0:
            asked.append(np.asarray(t).tobytes())
        return own_cost(rbd, t, *args, **options)

    monkeypatch.setattr(_windows, "_own_cost", counted_cost)
    once = plain(rbd.expected_npv(300.0, **kwargs))
    assert asked and len(set(asked)) == len(asked)
    # Each rate's costs worked out apart: the same values.
    asked.clear()
    monkeypatch.setattr(_windows, "_discounted_cost", _apart)
    assert plain(rbd.expected_npv(300.0, **kwargs)) == once
    assert len(set(asked)) < len(asked)


def _apart(*args, **options):
    """``_windows._discounted_cost`` keeping nothing across rates."""
    options.pop("undiscounted", None)
    return _DISCOUNTED_COST(*args, **options)


@pytest.mark.parametrize("shape", [0.4, 1.5, 12.0])
def test_barlow_proschan_asks_little_of_the_lives(shape):
    model = W([100.0, shape])
    sf, points = counted(model.sf)

    class Life:
        ff, qf = model.ff, model.qf

    Life.sf = staticmethod(sf)
    names = "abcde"
    rbd = NonRepairableRBD(
        [("s", n) for n in names]
        + [(n, "vote") for n in names]
        + [("vote", "t")],
        {**dict.fromkeys(names, Life()), "vote": E([0.001])},
        k={"vote": 3},
    )
    shares = rbd.barlow_proschan_importance(np.linspace(1.0, 200.0, 50))
    np.testing.assert_allclose(shares["a"], shares["e"], rtol=1e-12)
    np.testing.assert_allclose(sum(shares.values()), 1.0, rtol=1e-12)
    assert sum(points) / len(names) < 20_000


def test_a_life_that_mostly_ends_at_once_takes_no_finer_a_grid(monkeypatch):
    # A Gamma of shape 0.11: half its units have failed by 12 hours, and a
    # tenth last past 2,900. The grid's steps are of the second, and the
    # early grids follow the first: at a thousand steps of the median it had
    # four million, and what they held ran a machine out of memory.
    from repyability.rbd import _point_availability

    sizes = []
    followed = _point_availability._grid_curve

    def grid_curve(*args, **kwargs):
        sizes.append(args[5])
        return followed(*args, **kwargs)

    monkeypatch.setattr(_point_availability, "_grid_curve", grid_curve)

    def rbd(life):
        repair = surv.LogNormal.from_params([0.1, 1.5])
        spec = {"reliability": life, "repairability": repair}
        return RepairableRBD([("s", "p"), ("p", "t")], {"p": spec})

    shape, rate = 0.11, 1e-4
    steep = rbd(surv.Gamma.from_params([shape, rate]))
    t = np.array([0.3, 60.0, 9e4])
    down = steep.point_unavailability(t)
    assert max(sizes) < 600_000
    # Long in service it is down for its repairs' share of the time.
    mttr = math.exp(0.1 + 1.5**2 / 2)
    share = mttr / (shape / rate + mttr)
    assert down[-1] == pytest.approx(share, rel=1e-4)
    # So many units dead on arrival that the median is one of the first to
    # fail of the rest.
    sizes.clear()
    dead = surv.Weibull.from_params([270.0, 0.54], f0=0.49)
    rbd(dead).point_unavailability(8e3)
    assert max(sizes) < 600_000


def test_a_life_that_is_not_steep_keeps_its_steps():
    # One that wears out, one no steeper than an exponential's, one with a
    # guaranteed time and one of which most are dead on arrival.
    for life in (
        W([1000.0, 2.0]),
        surv.Weibull.from_params([1000.0, 0.2], gamma=50.0),
        surv.Weibull.from_params([1000.0, 3.0], f0=0.6),
    ):
        assert _curves._steep_scale(life) == 0.0
    slow = W([1000.0, 0.9])
    assert (
        0.0 < _curves._steep_scale(slow) / 16.0 < _curves._up_scale(slow, None)
    )


def test_reading_before_each_point_takes_its_rows_in_turn(monkeypatch):
    # Of the starts of a standby pair's cycle, a row for each of hundreds of
    # cells at hundreds of thousands of times, a score of copies at once
    # took all the memory. The same values, to the last bit, however many
    # rows are read at once.
    from repyability.rbd import _lagged

    rng = np.random.default_rng(5)
    ends = np.append(0.0, np.geomspace(0.02, 9.0, 40))
    values = np.cumsum(rng.random((40, 801)), axis=1)
    whole = _lagged.While(values, ends, 0.01)
    rows = []
    read = _lagged._before
    monkeypatch.setattr(
        _lagged,
        "_before",
        lambda some, *args: rows.append(len(some)) or read(some, *args),
    )
    monkeypatch.setattr(_lagged, "TOGETHER", 3 * 801)
    parts = _lagged.While(values, ends, 0.01)
    assert max(rows) == 3
    np.testing.assert_array_equal(parts.over, whole.over)
    np.testing.assert_array_equal(parts.adds(ends), whole.adds(ends))
