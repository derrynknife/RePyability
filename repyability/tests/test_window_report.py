"""The work and cost in each of a run of windows from a state
(``expected_events_by_window``, ``cost_by_window``): checked against the
exact counts over the whole span (windows add), hand-worked schedules,
a closed form, and the simulation."""

import numpy as np
import pytest
import surpyval as surv

from repyability import CostByWindow, EventsByWindow, NodeState, RepairableRBD

W = surv.Weibull.from_params
E = surv.Exponential.from_params
FIXED = surv.ExactEventTime.from_params


def plant(**options):
    return RepairableRBD(
        [
            ("s", "pump"),
            ("pump", "valve"),
            ("valve", "sensor"),
            ("sensor", "t"),
        ],
        {
            "pump": {
                "reliability": W([9000.0, 2.5]),
                "repairability": surv.LogNormal.from_params(
                    [np.log(8.0), 0.5]
                ),
                "preventive": {"interval": 6000.0, "duration": FIXED([4.0])},
            },
            "valve": {
                "reliability": W([20000.0, 1.5]),
                "repairability": E([1 / 12.0]),
                "preventive": {
                    "interval": 8760.0,
                    "policy": "block",
                    "duration": FIXED([6.0]),
                },
            },
            "sensor": {
                "reliability": E([1 / 50000.0]),
                "repairability": "instant",
                "inspection": {"interval": 4380.0},
            },
        },
        **options,
    )


STATE = {
    "pump": NodeState(age=5200.0),
    "valve": NodeState(age=7000.0, since_scheduled=7000.0),
    "sensor": NodeState(age=3000.0, since_scheduled=3000.0),
}


def bearing():
    return RepairableRBD(
        [("s", "b"), ("b", "t")],
        {
            "b": {
                "reliability": W([365.0, 2.0]),
                "repairability": "instant",
                "replace_cost": 400.0,
                "preventive": {
                    "interval": 180.0,
                    "policy": "block",
                    "cost": 100.0,
                },
            }
        },
    )


BEARING_STATE = {"b": NodeState(age=224.0, since_scheduled=159.0)}


def test_the_windows_add_up_to_the_whole_span():
    rbd = plant()
    windows = rbd.expected_events_by_window(width=730.0, count=12, state=STATE)
    whole = rbd.expected_events(730.0 * 12, state=STATE)
    assert isinstance(windows, EventsByWindow)
    for table, total in (
        (windows.node_preventive, whole.node_preventive),
        (windows.node_failures, whole.node_failures),
        (windows.node_inspections, whole.node_inspections),
    ):
        for node in total:
            assert table[node].sum() == pytest.approx(total[node], abs=1e-9)
    assert windows.system_planned_outages.sum() == pytest.approx(
        whole.system_planned_outages, abs=1e-9
    )
    assert min(v.min() for v in windows.node_failures.values()) >= 0.0


def test_the_planners_year_matches_the_hand_worked_table():
    windows = plant().expected_events_by_window(
        width=730.0, count=12, state=STATE
    )
    pump = windows.node_preventive["pump"].round(2)
    assert pump.tolist() == [0, 0.9, 0, 0, 0, 0, 0, 0, 0.05, 0.65, 0, 0.01]
    # The pump's first chance is R(6000) / R(5200), by hand.
    life = W([9000.0, 2.5])
    assert windows.node_preventive["pump"][1] == pytest.approx(
        life.sf(6000.0) / life.sf(5200.0), abs=1e-6
    )
    # Block replacement of the valve at 8760: certain, 1760 h away, in
    # window 3 (1460 to 2190); the sensor's tests at 4380: 1380 h away,
    # in window 2, then 4380 h later, in window 8.
    # (skipped while the valve is down in a repair, so a hair below 1)
    assert windows.node_preventive["valve"].round(2).tolist() == (
        [0, 0, 1] + [0] * 9
    )
    assert windows.node_inspections["sensor"].round(6).tolist() == (
        [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    )
    # A task and a system outage are different counts.
    assert (
        windows.system_planned_outages[1] < windows.node_preventive["pump"][1]
    )


def test_uneven_windows_and_width_and_count_agree():
    rbd = plant()
    even = rbd.expected_events_by_window(width=500.0, count=4, state=STATE)
    listed = rbd.expected_events_by_window(
        [500.0, 1000.0, 1500.0, 2000.0], state=STATE
    )
    np.testing.assert_allclose(
        even.node_failures["pump"], listed.node_failures["pump"]
    )
    uneven = rbd.expected_events_by_window([300.0, 2000.0], state=STATE)
    assert uneven.starts.tolist() == [0.0, 300.0]
    assert uneven.node_failures["pump"].sum() == pytest.approx(
        even.node_failures["pump"].sum(), abs=1e-9
    )


def test_a_unit_in_its_long_run_state_fails_at_a_steady_rate():
    lam, mu = 0.01, 0.2
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {"c": {"reliability": E([lam]), "repairability": E([mu])}},
    )
    windows = rbd.expected_events_by_window(
        width=50.0, count=4, state="stationary"
    )
    # lam * availability * time, in every window.
    expected = lam * mu / (lam + mu) * 50.0
    np.testing.assert_allclose(windows.system_failures, expected, rtol=1e-5)


def test_the_windows_must_be_given_properly():
    rbd = plant()
    for bad in (
        dict(),
        dict(width=10.0),
        dict(ends=[10.0], width=10.0, count=1),
        dict(ends=[0.0, 5.0]),
        dict(ends=[5.0, 5.0]),
        dict(width=-1.0, count=2),
        dict(width=10.0, count=0),
    ):
        with pytest.raises(ValueError):
            rbd.expected_events_by_window(**bad)


def test_costs_by_hand_on_a_nearly_unfailing_bearing():
    # Shuts every 180 days, the next in 21: at 21, 201, 381, ... A bearing
    # that never fails costs exactly $100 a shut.
    rbd = RepairableRBD(
        [("s", "b"), ("b", "t")],
        {
            "b": {
                "reliability": E([1e-12]),
                "repairability": "instant",
                "replace_cost": 400.0,
                "preventive": {
                    "interval": 180.0,
                    "policy": "block",
                    "cost": 100.0,
                },
            }
        },
    )
    out = rbd.cost_by_window(
        [82.0, 447.0], state=BEARING_STATE, mc_samples=50, seed=1
    )
    assert out.mean.round(6).tolist() == [100.0, 200.0]
    assert out.samples.tolist() == [[100.0] * 50, [200.0] * 50]
    assert out.outcomes(1) == [{"cost": 200.0, "share": 1.0}]
    assert out.probability_above(150.0).tolist() == [0.0, 1.0]


def test_cost_means_agree_with_the_simulation_and_add_up():
    rbd = bearing()
    ends = [82.0, 447.0, 813.0, 1086.0]
    out = rbd.cost_by_window(
        ends, state=BEARING_STATE, mc_samples=20_000, seed=1
    )
    assert isinstance(out, CostByWindow)
    whole = rbd.expected_cost(1086.0, state=BEARING_STATE).mean
    assert out.mean.sum() == pytest.approx(whole, rel=1e-12)
    # README's every-shut policy: 1,155 over 1,086 days.
    assert whole == pytest.approx(1155.0, abs=0.5)
    assert np.all(
        np.abs(out.simulated_mean - out.mean) < 4 * out.standard_error
    )
    assert out.samples.min() >= 0.0
    # The same histories cut at each end: the windows add to one run.
    run = rbd.cost(
        1086.0,
        state=BEARING_STATE,
        mc_samples=20_000,
        seed=1,
        control_variate=False,
        conditional=False,
    )
    np.testing.assert_allclose(out.samples.sum(axis=0), run.samples)


def test_outcomes_percentiles_and_budgets():
    rbd = bearing()
    out = rbd.cost_by_window(
        [263.0, 629.0], state=BEARING_STATE, mc_samples=20_000, seed=1
    )
    first = out.outcomes(0)
    assert sum(o["share"] for o in first) == pytest.approx(1.0)
    assert [o["cost"] for o in first] == sorted(o["cost"] for o in first)
    # Costs come in steps of $100 shut and $400 failure.
    assert all(o["cost"] % 100.0 == 0.0 for o in first)
    # README: more than $200 (any failure) in about 29% of the first window.
    assert out.probability_above(200.0)[0] == pytest.approx(0.29, abs=0.02)
    assert out.percentiles.shape == (2, 3)
    assert out.levels == (10.0, 50.0, 90.0)
    np.testing.assert_allclose(out.percentiles[:, 1], out.percentile(50.0))
    # Ranges do not add.
    assert out.total_percentile(90.0) <= out.percentile(90.0).sum()
    assert out.to_dict()["n_simulations"] == 20_000


def test_the_same_seed_gives_the_same_answer():
    a = bearing().cost_by_window(width=100.0, count=3, mc_samples=200, seed=5)
    b = bearing().cost_by_window(width=100.0, count=3, mc_samples=200, seed=5)
    np.testing.assert_array_equal(a.samples, b.samples)


def compressor_and_filters():
    """A compressor feeding two filters in parallel, each run two thirds
    of the time, with lost output priced: a user's case, whose unseeded
    windows cost less than nothing in some simulations."""
    sigma = 0.5
    comp = {
        "reliability": W([6000.0, 2.5]),
        "repairability": surv.LogNormal.from_params(
            [np.log(24.0) - sigma**2 / 2, sigma]
        ),
        "repair_cost": 15000.0,
        "duty": 2 / 3,
    }
    filt = {
        "reliability": E([1 / 4000.0]),
        "repairability": E([1 / 12.0]),
        "duty": 2 / 3,
    }
    return RepairableRBD(
        [("s", "c"), ("c", "fA"), ("c", "fB"), ("fA", "t"), ("fB", "t")],
        {"c": comp, "fA": dict(filt), "fB": dict(filt)},
        downtime_cost_rate=2000.0,
    )


def unseeded(call, k):
    """``call()`` with numpy's global RNG seeded with ``k`` (restored
    after), and the seed an unseeded call draws from it."""
    from repyability.rbd._streams import shared_seed

    kept = np.random.get_state()
    try:
        np.random.seed(k)
        drawn = shared_seed(None)
        np.random.seed(k)
        return call(), drawn
    finally:
        np.random.set_state(kept)


def test_an_unseeded_call_cuts_one_set_of_histories():
    # Each window's run drew its own histories when no seed was given, so
    # a window's cost (a run to its end less a run to its start) was
    # often below 0: about 3,700 of 26,000 here, the least -309,000.
    rbd = compressor_and_filters()
    ends = [216.0, 960.0, 1704.0, 2376.0, 3120.0, 3840.0]
    out, drawn = unseeded(lambda: rbd.cost_by_window(ends, mc_samples=500), 11)
    assert out.samples.min() >= 0.0
    # The seeded call of the seed drawn: the same histories.
    seeded = rbd.cost_by_window(ends, mc_samples=500, seed=drawn)
    np.testing.assert_array_equal(out.samples, seeded.samples)
    run = rbd.cost(
        ends[-1],
        mc_samples=500,
        seed=drawn,
        control_variate=False,
        conditional=False,
    )
    np.testing.assert_allclose(out.samples.sum(axis=0), run.samples)


def test_an_unseeded_forecast_is_a_seeded_one():
    from repyability.schedule import (
        CalendarContext,
        DutyPlan,
        Shifts,
        UsageForecast,
        events_by_period,
    )

    frame = UsageForecast.calendar("2027-01-01", "2027-04-01")
    shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2027-01-01", "2027-04-01"
    )
    spec = {
        "reliability": W([300.0, 2.0]),
        "repairability": E([0.125]),
        "repair_cost": 100.0,
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})

    def months(seed=None):
        return events_by_period(
            rbd,
            CalendarContext(frame, {"a": shifts}),
            cost=True,
            discount=0.07,
            mc_samples=300,
            seed=seed,
        )

    out, drawn = unseeded(months, 4)
    assert out.cost.samples.min() >= 0.0
    assert np.all(out.expected_npv >= 0.0)
    seeded = months(drawn)
    np.testing.assert_array_equal(out.cost.samples, seeded.cost.samples)
    np.testing.assert_array_equal(out.expected_npv, seeded.expected_npv)
    np.testing.assert_array_equal(
        out.events.node_failures["a"], seeded.events.node_failures["a"]
    )


def test_auto_chooses_the_engine_once_for_every_window(monkeypatch):
    # Each window's run goes to its end: "auto" chooses the engine once,
    # by the simulations of all of them (as many to the last end as
    # simulate the same time), so that runs too short on their own to
    # repay loading the compiled loop are compiled when together they
    # do, and every run is on the same engine. The same samples.
    pytest.importorskip("numba")
    from repyability.rbd import _compiled

    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            node: {
                "reliability": W([150.0 + 50.0 * i, 2.0]),
                "repairability": E([1 / 5.0]),
                "repair_cost": 40.0,
            }
            for i, node in enumerate("ab")
        },
        downtime_cost_rate=3.0,
    )
    kwargs = dict(width=100.0, count=4, mc_samples=50, seed=3)
    python = rbd.cost_by_window(engine="python", **kwargs)
    asked, compiled = [], []
    worthwhile, runner = _compiled.worthwhile, _compiled.Runner

    def asks(plan, N, name=None):
        asked.append(N)
        return worthwhile(plan, N, name)

    def runs(*args, **more):
        compiled.append(True)
        return runner(*args, **more)

    monkeypatch.setattr(_compiled, "worthwhile", asks)
    monkeypatch.setattr(_compiled, "Runner", runs)
    monkeypatch.setattr(_compiled, "compiled", lambda: False)
    # (The loop in numba's cache on disk: loaded, not compiled.)
    monkeypatch.setattr(_compiled, "cached", lambda: True)
    short = rbd.cost_by_window(**kwargs)
    # 50 simulations to 100, 200, 300 and 400: 125 to 400, asked once.
    assert asked == [125]
    assert not compiled
    monkeypatch.setattr(_compiled, "AUTO_DRAWS", 1)
    long = rbd.cost_by_window(**kwargs)
    assert asked == [125, 125]
    assert len(compiled) == 4
    for found in (short, long):
        np.testing.assert_array_equal(found.samples, python.samples)
        np.testing.assert_array_equal(found.mean, python.mean)


def test_a_run_refused_says_so_whatever_the_engine():
    # Choosing the engine first changes no refusal: the run's own.
    rbd = bearing()
    with pytest.raises(ValueError, match="mc_samples"):
        rbd.cost_by_window(width=100.0, count=2, mc_samples=0, seed=1)
    with pytest.raises(ValueError):
        rbd.cost_by_window(
            width=100.0, count=2, mc_samples=10, seed=1, working_nodes=["x"]
        )


@pytest.mark.parametrize("held", [None, ["sensor"]])
def test_the_choice_for_every_window_is_the_last_run_s(monkeypatch, held):
    # The engine is chosen for all the windows by what the run to the
    # last end is given to choose by: the same streams, states and
    # capacity, and the default number of simulations, with only their
    # number scaled to the time all the runs simulate.
    from repyability.rbd import _runs

    asked = []
    choose = _runs._simulation_engine

    def spy(diagram, engine, plan, capacity, N, here=True, states=None):
        streams = {
            name: (spec.kind, spec.rows, spec.width)
            for name, spec in plan.specs.items()
        }
        asked.append((engine, streams, capacity, N, states))
        return choose(diagram, engine, plan, capacity, N, here, states)

    monkeypatch.setattr(_runs, "_simulation_engine", spy)
    costed = plant(downtime_cost_rate=10.0)
    state = {n: at for n, at in STATE.items() if n not in (held or ())}
    costed.cost_by_window(
        [100.0, 250.0, 400.0], state=state, seed=4, working_nodes=held
    )
    whole, last = asked[0], asked[-1]
    assert len(asked) == 4
    assert whole[0] == "auto"
    assert (whole[1], whole[2], whole[4]) == (last[1], last[2], last[4])
    # 10,000 simulations to 100, 250 and 400: 18,750 to 400.
    assert (whole[3], last[3]) == (18_750, 10_000)
