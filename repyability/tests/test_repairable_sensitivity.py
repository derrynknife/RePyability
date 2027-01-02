"""A repairable diagram's parameter sensitivity (#192): the derivative of
its availability (long-run, at times, over a window) and its cost rate in
each lever, and the change one more standby unit or repair crew makes.

Checked against closed forms for exponential units, against differences of
the system rebuilt by hand, and against the system's Birnbaum importance
times its components' own derivatives, which the structure function's
linearity in each component makes exact."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.special import digamma

from repyability import BetaFactor, CCFGroup, RepairableRBD
from repyability.rbd import _any_lives, _crews, _sensitivity
from repyability.tests.catalogue import repairable_kinds

E, W = surv.Exponential.from_params, surv.Weibull.from_params


def exponential(life, repair, **more):
    return {"reliability": E([life]), "repairability": E([repair]), **more}


def one(life=0.01, repair=0.1, **more):
    return RepairableRBD(
        [("s", "c"), ("c", "t")], {"c": exponential(life, repair)}, **more
    )


def a_b_then_c(**specs):
    """a and b in parallel, then c."""
    edges = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]
    return RepairableRBD(edges, specs)


def test_a_single_unit_in_closed_form():
    lam, mu = 0.01, 0.1
    k = lam + mu
    long_run = one(lam, mu).parameter_sensitivity()["c"]
    assert long_run["reliability.failure_rate"] == pytest.approx(
        -mu / k**2, rel=1e-7
    )
    assert long_run["repairability.failure_rate"] == pytest.approx(
        lam / k**2, rel=1e-7
    )
    # A(t) = mu / k + lam / k exp(-k t).
    t = np.array([1.0, 10.0, 60.0])
    decay = np.exp(-k * t)
    d_lam = -mu / k**2 + mu / k**2 * decay - lam / k * t * decay
    d_mu = lam / k**2 - lam / k**2 * decay - lam / k * t * decay
    at = one(lam, mu).parameter_sensitivity(x=t)["c"]
    # (The curves over time are numerical, to about 1e-7: their
    # derivatives to about 1e-4 of their size, 1e-3 early on.)
    np.testing.assert_allclose(at["reliability.failure_rate"], d_lam, 1e-3)
    np.testing.assert_allclose(at["repairability.failure_rate"], d_mu, 1e-3)
    # The cost rate: a repair at each failure, and the system's down time.
    cost = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {"c": exponential(lam, mu, repair_cost=200.0)},
        downtime_cost_rate=50.0,
    )
    rate = cost.parameter_sensitivity(of="cost_rate")["c"]
    # 200 lam mu / k + 50 lam / k, in lam: 200 mu^2 / k^2 + 50 mu / k^2.
    assert rate["reliability.failure_rate"] == pytest.approx(
        200.0 * mu**2 / k**2 + 50.0 * mu / k**2, rel=1e-6
    )


def plant(**more):
    return a_b_then_c(
        a=exponential(0.01, 0.1),
        b={
            "reliability": W([200.0, 2.0]),
            "repairability": E([0.2]),
            "preventive": {
                "interval": 100.0,
                "policy": "block",
                "duration": E([0.5]),
            },
            **more,
        },
        c={"reliability": W([600.0, 1.5]), "repairability": E([0.5])},
    )


def by_hand(rbd, node, key, value, evaluate):
    """``evaluate`` of ``rbd`` rebuilt with ``node``'s spec's ``key`` (a
    path of keys) at ``value``."""
    args = rbd._init_args
    spec = dict(args["components"][node])
    *path, last = key
    inner = spec
    for part in path:
        inner[part] = dict(inner[part])
        inner = inner[part]
    inner[last] = value
    return evaluate(
        RepairableRBD(
            **{**args, "components": {**args["components"], node: spec}}
        )
    )


def test_the_long_run_is_the_birnbaum_importance_times_the_node():
    rbd = a_b_then_c(
        a=exponential(0.01, 0.1),
        b=exponential(0.02, 0.25),
        c=exponential(0.002, 0.5),
    )
    sensitivity = rbd.parameter_sensitivity()
    birnbaum = rbd.birnbaum_importance()
    for node, (lam, mu) in {
        "a": (0.01, 0.1),
        "b": (0.02, 0.25),
        "c": (0.002, 0.5),
    }.items():
        k = lam + mu
        assert sensitivity[node]["reliability.failure_rate"] == pytest.approx(
            birnbaum[node] * -mu / k**2, rel=1e-7
        )
        assert sensitivity[node][
            "repairability.failure_rate"
        ] == pytest.approx(birnbaum[node] * lam / k**2, rel=1e-7)


@pytest.mark.parametrize(
    "lever, key",
    [
        ("reliability.alpha", ("reliability",)),
        ("preventive.duration.failure_rate", ("preventive", "duration")),
    ],
)
def test_over_time_the_component_alone_is_the_system(lever, key):
    rbd = plant()
    model = {
        "reliability.alpha": lambda v: W([v, 2.0]),
        "preventive.duration.failure_rate": lambda v: E([v]),
    }[lever]
    value = {
        "reliability.alpha": 200.0,
        "preventive.duration.failure_rate": 0.5,
    }[lever]
    t = np.array([30.0, 150.0, 420.0])

    def moved(evaluate):
        return slope(
            lambda v: by_hand(rbd, "b", key, model(v), evaluate),
            value,
            1e-3 * value,
        )

    at = rbd.parameter_sensitivity(x=t, rel_step=1e-3)["b"][lever]
    np.testing.assert_allclose(
        at, moved(lambda r: r.point_availability(t)), rtol=1e-6, atol=1e-12
    )
    window = rbd.parameter_sensitivity(window=500.0, rel_step=1e-3)["b"][lever]
    assert window == pytest.approx(
        moved(lambda r: r.mission_availability(500.0)), rel=1e-5
    )


def slope(evaluate, value, h):
    """The slope of ``evaluate`` at ``value``: central differences at ``h``
    and half of it, taken on to a step of 0 (one alone is off by the square
    of its step, more than the sensitivities are)."""
    wide, narrow = (
        (evaluate(value + x) - evaluate(value - x)) / (2.0 * x)
        for x in (h, h / 2.0)
    )
    return (4.0 * narrow - wide) / 3.0


def test_a_lever_that_moves_the_curve_s_breaks_over_a_window():
    # The interval moves b's replacements: differenced on the system.
    rbd = plant()

    def available(interval, window):
        return by_hand(
            rbd,
            "b",
            ("preventive", "interval"),
            interval,
            lambda r: r.mission_availability(window),
        )

    found = rbd.parameter_sensitivity(window=460.0, rel_step=1e-3)
    assert found["b"]["preventive.interval"] == pytest.approx(
        slope(lambda v: available(v, 460.0), 100.0, 0.1), rel=1e-6
    )
    # The fifth replacement is at the end of a window of 500: a shorter
    # interval has its down time in the window, and a longer one does not,
    # so that there is a slope either way and none at it.
    at = available(100.0, 500.0)
    longer = (available(100.01, 500.0) - at) / 0.01
    shorter = (at - available(99.99, 500.0)) / 0.01
    assert abs(longer) < 1e-6 and shorter > 8e-4
    with pytest.warns(UserWarning, match="no slope in 'preventive.interval'"):
        found = rbd.parameter_sensitivity(window=500.0, rel_step=1e-3)
    assert math.isnan(found["b"]["preventive.interval"])


def test_calendar_levers_in_the_long_run():
    # Alone on its calendar, b's interval is differenced on the system; with
    # c's tests sharing it, its schedule is taken apart from theirs.
    alone = plant()
    direct = alone.parameter_sensitivity()["b"]["preventive.interval"]
    birnbaum = alone.birnbaum_importance()["b"]
    h = 1e-5 * 100.0
    unit = RepairableRBD(
        [("s", "b"), ("b", "t")], {"b": alone._init_args["components"]["b"]}
    )

    def own(value):
        return by_hand(
            unit,
            "b",
            ("preventive", "interval"),
            value,
            lambda r: r.mean_availability(),
        )

    apart = birnbaum * (own(100.0 + h) - own(100.0 - h)) / (2 * h)
    # Alone on its calendar the two agree: the others do not vary with it.
    assert direct == pytest.approx(apart, rel=1e-6)
    shared = a_b_then_c(
        a=exponential(0.01, 0.1),
        b=alone._init_args["components"]["b"],
        c={
            "reliability": E([0.002]),
            "repairability": E([0.5]),
            "inspection": {"interval": 50.0},
        },
    )
    values = shared.parameter_sensitivity()
    birnbaum = shared.birnbaum_importance()["b"]
    assert values["b"]["preventive.interval"] == pytest.approx(
        birnbaum * (own(100.0 + h) - own(100.0 - h)) / (2 * h), rel=1e-6
    )
    assert np.isfinite(values["c"]["inspection.interval"])


def test_schedules_that_repeat_together_too_rarely_are_refused():
    # A block interval moved off the tests' calendar (99.999 against 50)
    # repeats with it only after 100,000 tests: refused, before a grid too
    # large for memory is built.
    rbd = a_b_then_c(
        a=exponential(0.01, 0.1),
        b={
            "reliability": W([200.0, 2.0]),
            "repairability": E([0.2]),
            "preventive": {"interval": 99.999, "policy": "block"},
        },
        c={
            "reliability": E([0.002]),
            "repairability": E([0.5]),
            "inspection": {"interval": 50.0},
        },
    )
    with pytest.raises(NotImplementedError, match="too long a time"):
        rbd.mean_availability()


def test_discrete_levers():
    # One more crew: the pair repaired at once, instead of in turn.
    crewed = a_b_then_c(
        a=exponential(0.01, 0.1),
        b=exponential(0.01, 0.1),
        c=exponential(0.002, 0.5),
    )
    crewed = RepairableRBD(**{**crewed._init_args, "repair_crews": 1})
    more = RepairableRBD(**{**crewed._init_args, "repair_crews": 2})
    change = crewed.parameter_sensitivity()[None]["repair_crews"]
    assert change == pytest.approx(
        more.mean_availability() - crewed.mean_availability(), rel=1e-9
    )
    # One more standby unit.
    pair = {**exponential(0.01, 0.1), "standby": {"units": 2}}
    standby = a_b_then_c(
        a=exponential(0.01, 0.1), b=pair, c=exponential(0.002, 0.5)
    )
    larger = by_hand(
        standby, "b", ("standby", "units"), 3, lambda r: r.mean_availability()
    )
    assert standby.parameter_sensitivity()["b"][
        "standby.units"
    ] == pytest.approx(larger - standby.mean_availability(), rel=1e-9)
    # Over time, the component alone: the same as the system rebuilt.
    t = np.array([20.0, 200.0])
    over = standby.parameter_sensitivity(x=t)["b"]["standby.units"]
    larger = by_hand(
        standby,
        "b",
        ("standby", "units"),
        3,
        lambda r: r.point_availability(t),
    )
    np.testing.assert_allclose(
        over, larger - standby.point_availability(t), rtol=1e-9, atol=1e-14
    )


def test_a_common_cause_group_s_levers():
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {
            "a": exponential(0.01, 0.1),
            "b": exponential(0.01, 0.1),
            "c": exponential(0.002, 0.5),
        },
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    )
    values = rbd.parameter_sensitivity()
    assert set(values) == {("a", "b"), "c"}
    group = values[("a", "b")]
    h = 1e-5 * 0.1

    def with_beta(beta):
        changed = RepairableRBD(
            **{
                **rbd._init_args,
                "ccf_groups": [
                    CCFGroup(["a", "b"], BetaFactor(beta, basis="rate"))
                ],
            }
        )
        return changed.mean_availability()

    assert group["ccf_beta"] == pytest.approx(
        (with_beta(0.1 + h) - with_beta(0.1 - h)) / (2 * h), rel=1e-6
    )
    # The members' life rate, moved for both at once.
    assert group["reliability.failure_rate"] < 0.0
    # Over time, the system rebuilt.
    over = rbd.parameter_sensitivity(x=[50.0])[("a", "b")]["ccf_beta"]
    assert np.isfinite(over)


def test_held_nodes_and_unit_costs():
    rbd = plant()
    held = rbd.parameter_sensitivity(working_nodes=["c"])
    assert all(v == 0.0 for v in held["c"].values())
    costs = {
        ("b", "preventive.interval"): 50.0,
        ("a", "repairability.failure_rate"): 2e3,
    }
    ranked = rbd.parameter_sensitivity(unit_costs=costs)
    plain = rbd.parameter_sensitivity()
    assert {(k, n) for k, v in ranked.items() for n in v} == set(costs)
    for (key, name), cost in costs.items():
        assert ranked[key][name] == pytest.approx(plain[key][name] / cost)


def test_both_quantities_at_once():
    rbd = plant()
    rbd = RepairableRBD(**{**rbd._init_args, "downtime_cost_rate": 10.0})
    both = rbd.parameter_sensitivity(of=("availability", "cost_rate"))
    assert set(both) == {"availability", "cost_rate"}
    assert both["availability"] == rbd.parameter_sensitivity()
    assert both["cost_rate"] == rbd.parameter_sensitivity(of="cost_rate")
    # Over a window: the expected cost per unit time.
    window = rbd.parameter_sensitivity(
        window=300.0, of="cost_rate", rel_step=1e-3
    )

    def mean_rate(alpha):
        return by_hand(
            rbd,
            "b",
            ("reliability",),
            W([alpha, 2.0]),
            lambda r: r.expected_cost(300.0).mean / 300.0,
        )

    assert window["b"]["reliability.alpha"] == pytest.approx(
        slope(mean_rate, 200.0, 1e-3 * 200.0), rel=1e-6
    )


def test_what_it_refuses():
    rbd = plant()
    with pytest.raises(ValueError, match="not both"):
        rbd.parameter_sensitivity(x=1.0, window=10.0)
    with pytest.raises(ValueError, match="window, not x"):
        rbd.parameter_sensitivity(x=1.0, of="cost_rate")
    with pytest.raises(ValueError, match="state is where"):
        rbd.parameter_sensitivity(state="stationary")
    with pytest.raises(ValueError, match="rel_step"):
        rbd.parameter_sensitivity(rel_step=0.0)
    with pytest.raises(ValueError, match="of must be"):
        rbd.parameter_sensitivity(of="reliability")
    with pytest.raises(ValueError, match="not levers"):
        rbd.parameter_sensitivity(unit_costs={("b", "nothing"): 1.0})
    imperfect = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": W([100.0, 2.0]),
                "repairability": E([0.1]),
                "repair": {"model": "kijima1", "q": 0.5},
            }
        },
    )
    with pytest.raises(NotImplementedError):
        imperfect.parameter_sensitivity()


def test_the_q_of_kijima_2_minimal_repair_is_left_out_over_time():
    # Minimal repair (q = 1) is the one Kijima II repair the values over
    # time take, so the derivative in q does not exist there: the
    # sensitivities over time leave the lever out (they reported nan),
    # while levers() still lists it for with_levers. Under Kijima I it is
    # its difference from below (test_the_q_of_kijima_1_over_time).
    W = surv.Weibull.from_params
    rbd = a_b_then_c(
        a={
            "reliability": W([10.0, 1.5]),
            "repairability": surv.LogNormal.from_params([1.5, 0.5]),
            "repair": {"model": "kijima2", "q": 1.0},
        },
        b=exponential(0.01, 0.1),
        c=exponential(0.02, 0.1),
    )
    for asked in ({"x": [20.0]}, {"window": 50.0}):
        report = rbd.parameter_sensitivity(**asked)
        assert "repair.q" not in report["a"]
        assert set(report["a"]) == {
            "reliability.alpha",
            "reliability.beta",
            "repairability.mu",
            "repairability.sigma",
        }
        assert all(
            np.isfinite(np.ravel(v)).all() for v in report["a"].values()
        )
    levers = [lever for lever in rbd.levers() if lever.key == "a"]
    assert "repair.q" in {lever.name for lever in levers}
    moved = rbd.with_levers({("a", "repair.q"): 0.9})
    assert moved.analysis_routes()["point_availability"].route == "refused"


@pytest.mark.parametrize("q", [0.5, 1.0])
def test_the_q_of_kijima_1_over_time(q):
    def rbd(q):
        return a_b_then_c(
            a={
                "reliability": surv.Weibull.from_params([10.0, 1.5]),
                "repairability": surv.LogNormal.from_params([1.5, 0.5]),
                "repair": {"model": "kijima1", "q": q},
            },
            b=exponential(0.01, 0.1),
            c=exponential(0.02, 0.1),
        )

    low, high = q - 1e-3, min(q + 1e-3, 1.0)
    x = [20.0]
    change = rbd(high).point_availability(x) - rbd(low).point_availability(x)
    slope = rbd(q).parameter_sensitivity(x=x)["a"]["repair.q"]
    assert slope == pytest.approx(change / (high - low), rel=2e-3)


#: The step the levers are moved by below, as a share of their values:
#: large enough that a difference of the whole system's values keeps its
#: digits (it loses them to cancellation as the step shrinks, where the
#: component's own difference does not).
STEP = 1e-2


#: What shapes the times of a group that is followed in a few stages, which
#: leave out as small a change as a slope takes (it is refused, as nan).
SHAPES_OF_STAGES = {
    ("standby group of three, two needed, gamma", "a", "reliability.alpha"),
}


def _rebuilt_difference(rbd, lever, of: str) -> float:
    """The lever's derivative by the ``slope`` of the whole diagram rebuilt
    with it moved each way; NaN where a side is not worked out."""

    def value(v) -> float:
        moved = rbd.with_levers({lever: v})
        if of == "availability":
            return -float(moved.mean_unavailability())
        return float(moved.expected_cost_rate())

    try:
        return slope(value, lever.value, STEP * abs(lever.value))
    except (ValueError, NotImplementedError):
        return math.nan


@pytest.mark.parametrize("of", ["availability", "cost_rate"])
@pytest.mark.parametrize("kind", sorted(repairable_kinds()))
def test_a_lever_of_one_component_against_the_diagram_rebuilt(kind, of):
    # In the long run, where the components are independent and constant
    # in time, a lever of one component moves the system by its Birnbaum
    # importance times the component's own change (and, for the cost
    # rate, its own costs): on every such diagram of the catalogue,
    # that is the difference of the whole diagram rebuilt, to 1e-6 of
    # it and the rounding of the system's value over the step.
    rbd = repairable_kinds()[kind]
    if not _sensitivity._constant(rbd):
        pytest.skip("coupled or on a calendar: the diagram is rebuilt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            found = rbd.parameter_sensitivity(of=of, rel_step=STEP)
            scale = abs(
                float(rbd.mean_unavailability())
                if of == "availability"
                else float(rbd.expected_cost_rate())
            )
        except (ValueError, NotImplementedError):
            pytest.skip("refused, as its route says")
        checked = 0
        for lever in rbd.levers():
            low, high = lever.bounds
            h = STEP * abs(lever.value)
            if (
                lever.key is None
                or isinstance(lever.key, tuple)
                or lever.discrete
                or h == 0.0
                or not low <= lever.value - h
                or not lever.value + h <= high
                or lever.name not in found.get(lever.key, {})
            ):
                continue
            rebuilt = _rebuilt_difference(rbd, lever, of)
            value = found[lever.key][lever.name]
            if (kind, lever.key, lever.name) in SHAPES_OF_STAGES:
                assert math.isnan(value), lever
                continue
            if math.isnan(rebuilt) or math.isnan(value):
                assert math.isnan(rebuilt) and math.isnan(value), lever
                continue
            # (Three times one difference's: ``slope`` has four of a half
            # step's less one, over three.)
            rounding = 3.0 * 64.0 * np.finfo(float).eps * scale / h
            assert abs(value - rebuilt) <= 1e-6 * abs(rebuilt) + rounding, (
                lever,
                value,
                rebuilt,
            )
            checked += 1
    assert checked or not rbd.levers()


@pytest.mark.parametrize(
    "kind",
    [kind for kind, rbd in repairable_kinds().items() if rbd._crews_couple()],
)
def test_a_lever_with_crews_to_wait_for_against_the_diagram_rebuilt(
    kind, monkeypatch
):
    # In the long run, a lever of components that wait for the repair crews
    # moves the system through the rates of the crews' chain: one solution
    # more of the chain gives the slope in every one of them, which is the
    # difference of the whole diagram rebuilt, a group's, a cascade's and a
    # crew's delay among them. Where how far a life or a repair has gone is
    # followed, the slope is as close as it is said to be, and the values that
    # are differenced are followed closely: those that two levels agree on are
    # off by enough to show in a difference.
    rbd = repairable_kinds()[kind]
    if rbd.analysis_routes()["mean_availability"].route == "refused":
        pytest.skip("refused, as its route says")
    found = rbd.parameter_sensitivity(rel_step=STEP)
    monkeypatch.setattr(
        _any_lives,
        "settled",
        lambda value, rtol, size: value(_any_lives.LEVELS[-1])[0],
    )
    checked = 0
    for lever in rbd.levers():
        if lever.discrete:
            continue
        value = found[lever.key][lever.name]
        rebuilt = _rebuilt_difference(rbd, lever, "availability")
        if math.isnan(rebuilt):
            # At the end of its range, or a delay's number of stages.
            continue
        rounding = 1e-12 / (STEP * abs(lever.value))
        moved = rbd.with_levers({lever: (1 + STEP) * lever.value})
        if _crews._wears(rbd) or _crews._wears(moved):
            close = _sensitivity._STAGED * rbd.mean_unavailability()
            rounding += close / abs(lever.value)
        assert value == pytest.approx(rebuilt, rel=1e-6, abs=rounding), lever
        checked += 1
    assert checked


def test_a_lever_of_one_component_keeps_its_digits_at_a_small_step():
    # A redundant component's lever moves the system by far less than
    # the system's own value: the difference of the system's values
    # loses digits as the step shrinks, the component's own does not.
    rbd = a_b_then_c(
        a={"reliability": W([500.0, 1.5]), "repairability": E([0.5])},
        b={"reliability": W([500.0, 1.5]), "repairability": E([0.5])},
        c=exponential(1e-3, 0.5),
    )
    # In closed form: 1 - u^2 of the pair, u the unavailability of each, in
    # series with c.
    life = 500.0 * math.gamma(1.0 + 1.0 / 1.5)
    down = 2.0 / (2.0 + life)
    c = 0.5 / (0.5 + 1e-3)
    worth = c * down * down * (1.0 - down)  # per unit of the log of the life
    right = {
        "reliability.alpha": worth / 500.0,
        "reliability.beta": -worth * float(digamma(1.0 + 1.0 / 1.5)) / 1.5**2,
        "repairability.failure_rate": worth / 0.5,
    }
    # (The smallest step taken is a quarter of the first, at which the
    # whole system's difference is off by 5e-6 to 5e-5 of each derivative.)
    coarse = rbd.parameter_sensitivity(rel_step=1e-5)["a"]
    fine = rbd.parameter_sensitivity(rel_step=4e-9)["a"]
    assert set(coarse) == set(right)
    for name, value in right.items():
        assert coarse[name] == pytest.approx(value, rel=1e-8)
        assert fine[name] == pytest.approx(value, rel=1e-6)
