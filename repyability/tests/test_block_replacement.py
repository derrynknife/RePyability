"""Exact long-run values of components under block replacement.

Under block replacement every ``T`` a unit is replaced at each multiple of
``T`` at which it is up, and a replacement due while it is down is skipped.
The references are closed forms: memoryless lives, whose block replacement
changes nothing; renewal functions known in closed form (instant repair);
components always up but for their replacements, which components replaced
at the same times take together; and, for the rest, the simulation.
"""

import math

import numpy as np
import pytest
import surpyval as surv

import repyability.rbd._block_replacement as block_replacement
from repyability import NodeState, RepairableRBD
from repyability.rbd import _long_run
from repyability.rbd._block_replacement import block_cycle

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LN = surv.LogNormal.from_params
FIXED = surv.ExactEventTime.from_params
INSTANT = FIXED([0.0])


def component(life, repair, interval, duration=None, **costs):
    preventive = {"interval": interval, "policy": "block"}
    if duration is not None:
        preventive["duration"] = duration
    if "cost" in costs:
        preventive["cost"] = costs.pop("cost")
    return {
        "reliability": life,
        "repairability": repair,
        "preventive": preventive,
        **costs,
    }


def alone(spec, **kwargs):
    return RepairableRBD([("s", "c"), ("c", "t")], {"c": spec}, **kwargs)


def pair(spec_a, spec_b, parallel=True):
    edges = (
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
        if parallel
        else [("s", "a"), ("a", "b"), ("b", "t")]
    )
    return RepairableRBD(edges, {"a": spec_a, "b": spec_b})


def erlang2_renewals(rate, t):
    """The renewal function of Erlang(2, rate) lives."""
    return rate * t / 2.0 - (1.0 - math.exp(-2.0 * rate * t)) / 4.0


# -- One component: closed forms --------------------------------------------


def test_memoryless_lives_are_not_helped():
    # An exponential unit is as good as new at any age, so replacing it
    # changes nothing: MTTF / (MTTF + MTTR), however the repairs run over
    # the block times.
    lam, mu = 0.01, 0.05
    for repair in (E([mu]), FIXED([1 / mu])):
        rbd = alone(component(E([lam]), repair, 150.0))
        assert rbd.mean_availability() == pytest.approx(
            mu / (lam + mu), abs=1e-7
        )
        assert rbd.system_failure_frequency() == pytest.approx(
            lam * mu / (lam + mu), rel=1e-6
        )


def test_instant_repair_counts_the_renewals():
    # Always up; M(T) failures per interval, M the renewal function, and
    # one replacement: the cost rate is (c_p + c_u * M(T)) / T.
    rate, T = 0.02, 150.0
    rbd = alone(
        component(
            surv.Gamma.from_params([2.0, rate]),
            "instant",
            T,
            replace_cost=10.0,
            cost=3.0,
        )
    )
    renewals = erlang2_renewals(rate, T)
    assert rbd.mean_availability() == pytest.approx(1.0, abs=1e-7)
    assert rbd.system_failure_frequency() == pytest.approx(
        renewals / T, rel=1e-6
    )
    assert rbd.expected_cost_rate() == pytest.approx(
        (3.0 + 10.0 * renewals) / T, rel=1e-6
    )


@pytest.mark.parametrize("policy", ["block", "condition"])
@pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "spread"])
@pytest.mark.parametrize("mean", [1e-2, 1e-6])
def test_a_quick_repair_keeps_its_digits(policy, fixed, mean):
    # Erlang(2) lives, replaced every T in no time and repaired in all but
    # none, far less than a cell of the grid over T: the downtime is the
    # renewal function's failures, of a mean repair each.
    rate, T = 1e-4, 8760.0
    spec = component(
        surv.Gamma.from_params([2.0, rate]),
        FIXED([mean]) if fixed else E([1.0 / mean]),
        T,
    )
    spec["preventive"]["policy"] = policy
    if policy == "condition":  # replaced at every inspection
        spec["preventive"]["threshold"] = 1e-9
    rbd = alone(spec)
    down = erlang2_renewals(rate, T) * mean / T
    assert rbd.mean_unavailability() == pytest.approx(down, rel=2e-5)
    assert _long_run._node_unavailability(rbd, "c") == pytest.approx(
        down, rel=2e-5
    )
    assert 1.0 - rbd.node_availability()["c"] == pytest.approx(
        down, rel=2e-5, abs=1e-15
    )


@pytest.mark.parametrize(
    "scale, repair, mean",
    [
        (3e8, W([3.0, 3.0]), 3.0 * math.gamma(4 / 3)),
        (1e10, E([1 / 250.0]), 250.0),
    ],
    ids=["a short repair", "a repair over several intervals"],
)
def test_a_long_run_of_next_to_no_failures_keeps_its_digits(
    scale, repair, mean
):
    # Replaced every 100 of a life of 3e8 or more, in no time: each failure
    # costs a mean repair, and an interval has one with probability 1.1e-13
    # or 1e-16.
    rbd = alone(component(W([scale, 2.0]), repair, 100.0))
    fails = -math.expm1(-((100.0 / scale) ** 2))
    assert rbd.mean_unavailability() == pytest.approx(
        fails * mean / 100.0, rel=1e-9, abs=0.0
    )


def test_replacements_of_any_length_go_on_past_the_next_ones_due():
    # A unit that all but never fails, replaced every 20 in a
    # Weibull(15, 1.2) time, which outlasts one interval with probability
    # 0.24 and five with 6e-5. One due in another is not done, so the
    # ``k``-th is with the probability ``begun[k]`` that none before it is
    # still going on.
    every, takes = 20.0, W([15.0, 1.2])
    spec = component(W([1e12, 2.0]), FIXED([1.0]), every, takes)
    lasts = takes.sf(every * np.arange(40))
    begun = [0.0, 1.0]
    for k in range(2, 40):
        begun.append(1.0 - np.dot(begun[k - 1 : 0 : -1], lasts[1:k]))
    k = np.array([1, 2, 3, 8, 20, 39])
    s = np.array([3.0, 11.0, 19.5])
    down = [
        [
            sum(
                begun[i - j] * float(takes.sf(j * every + x)) for j in range(i)
            )
            for x in s
        ]
        for i in k
    ]
    at = (every * k[:, None] + s).ravel()
    given = {"replace_at": every * np.arange(1, 40), "duration": takes}
    for rbd in (alone(spec), alone({**spec, "preventive": given})):
        np.testing.assert_allclose(
            rbd.point_unavailability(at), np.ravel(down), rtol=1e-8
        )
    # In the long run, one in the sum of the chances of outlasting each
    # number of intervals (the 100th is past any it lasts).
    share = 1.0 / float(np.sum(takes.sf(every * np.arange(100))))
    cycle = alone(spec).replacement_cycle("c")
    assert cycle.before == pytest.approx(share, rel=1e-8)
    assert cycle.after == pytest.approx(0.0, abs=1e-12)
    mean = float(takes.mean())
    assert alone(spec).mean_unavailability() == pytest.approx(
        share * mean / every, rel=1e-8
    )
    # And so on condition, where it is inspected when it is up: nine times
    # within ten intervals, that of the start itself being past.
    spec["preventive"].update(policy="condition", threshold=0.0)
    counts = alone(spec).expected_events(10 * every, state="stationary")
    assert counts.node_inspections["c"] == pytest.approx(9 * share, rel=1e-8)
    assert counts.node_preventive["c"] == pytest.approx(9 * share, rel=1e-8)


def test_a_unit_back_from_its_repair_just_before_it_is_replaced():
    # 4 hours into a repair of 10, with its next replacement in 8: back, as
    # new, at 6, and replaced at 8, unless it has failed since. No repair
    # begun after 6 is over by 16.
    rbd = alone(component(W([300.0, 2.0]), FIXED([10.0]), 100.0))
    state = {"c": NodeState(alive=False, down_for=4.0, since_scheduled=92.0)}

    def fails(age):
        return -np.expm1(-((np.asarray(age) / 300.0) ** 2))

    times = np.array([8.5, 9.0, 12.0, 15.0])
    np.testing.assert_allclose(
        rbd.point_unavailability(times, state=state),
        fails(2.0) + (1.0 - fails(2.0)) * fails(times - 8.0),
        rtol=1e-8,
    )


def test_a_replacement_that_takes_time():
    # Instant repair, replacements of a fixed d: up T - d of every T, with
    # failures only while up.
    lam, T, d = 0.01, 100.0, 4.0
    rbd = alone(component(E([lam]), "instant", T, FIXED([d])))
    assert rbd.mean_availability() == pytest.approx((T - d) / T, abs=1e-7)
    assert rbd.system_failure_frequency() == pytest.approx(
        lam * (T - d) / T, rel=1e-6
    )
    failures, planned = _long_run._outage_frequencies(rbd)
    assert planned == pytest.approx(1.0 / T, rel=1e-9)


def test_the_error_falls_as_the_square_of_the_step(monkeypatch):
    life, repair, duration = W([100, 2.5]), LN([1.5, 0.5]), LN([0.5, 0.3])
    results = []
    for steps in (1000, 2000, 4000):
        monkeypatch.setattr(block_replacement, "_MIN_STEPS", steps)
        monkeypatch.setattr(block_replacement, "_MAX_STEPS", steps)
        cycle = block_cycle(life, repair, duration, 60.0)
        results.append(np.array([cycle.up, cycle.length, cycle.failures]))
    coarse = np.abs(results[0] - results[2])
    fine = np.abs(results[1] - results[2])
    assert np.all(fine < 1e-6 * results[2])
    assert np.all(coarse / fine > 3.0)


def test_the_profiles_average_to_the_cycle():
    cycle = block_cycle(W([100, 2.5]), LN([1.5, 0.5]), LN([0.5, 0.3]), 60.0)
    assert cycle.availability.mean() == pytest.approx(
        cycle.up / cycle.length, abs=1e-7
    )
    assert cycle.failure_rate.mean() == pytest.approx(
        cycle.failures / cycle.length, rel=1e-7
    )
    # Down for its replacement just after a block time, if it was up.
    assert cycle.after == 0.0
    assert 0.9 < cycle.before < 1.0


@pytest.mark.parametrize("mean", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("shape", [0.7, 1.5, 2.5])
def test_failures_while_those_replaced_are_still_out(shape, mean):
    """Until a replacement is over, a unit that fails was in a repair at the
    block time, and is back from it since: after a repair that has no memory,
    at the rate ``exp(-u / mean) / mean``, ``u`` after the block time,
    however short the repair is beside a cell of the interval."""
    life = W([500.0, shape])
    spec = component(life, E([1.0 / mean]), 300.0, FIXED([5.0]))
    cycle = alone(spec).replacement_cycle("c")
    ends = cycle.phase[:4]
    x, weights = np.polynomial.legendre.leggauss(60)
    v = 0.5 * (x + 1.0)
    failed = [0.0]
    for t in ends[1:]:
        # (Closer and closer to either end of the time to ``t``.)
        since = 0.5 * t * v**8
        each = [
            np.exp(-u / mean) / mean * life.ff(t - u)
            for u in (since, t - since)
        ]
        failed.append(float(2.0 * t * v**7 * weights @ sum(each)))
    right = (1.0 - cycle.before) * np.diff(failed) / np.diff(ends)
    # (But for those of the units that fail again so soon.)
    again = life.ff(ends[1:])
    off = np.abs(cycle.failure_rate[:3] / right - 1.0)
    assert np.all(off < 1e-4 + again)


def test_one_component_matches_the_simulation():
    spec = component(
        W([100, 2.5]),
        LN([1.5, 0.5]),
        60.0,
        LN([0.5, 0.3]),
        repair_cost=10.0,
        downtime_cost=2.0,
        cost=3.0,
    )
    rbd = alone(spec)
    t = 50_000.0
    result = rbd.availability(
        t_simulation=t, mc_samples=20, seed=3, control_variate=False
    )
    window = result.mean_availability_interval()
    assert abs(rbd.mean_availability() - window.estimate) < 4 * (
        window.standard_error
    )
    cost = rbd.cost(
        t_simulation=t, mc_samples=20, seed=4, control_variate=False
    ).mean_interval()
    assert abs(rbd.expected_cost_rate() * t - cost.estimate) < 4 * (
        cost.standard_error
    )


def test_repairs_longer_than_the_interval():
    # The unit is often down at a block time: cycles run over several
    # intervals. Exact values against the simulation's long-run averages.
    spec = component(W([50, 1.5]), E([1 / 40.0]), 20.0)
    rbd = alone(spec)
    result = rbd.availability(
        t_simulation=50_000.0, mc_samples=20, seed=5, control_variate=False
    )
    window = result.mean_availability_interval()
    assert abs(rbd.mean_availability() - window.estimate) < 4 * (
        window.standard_error
    )


# -- Several components: replaced at the same times ---------------------------


@pytest.mark.parametrize("parallel", [True, False], ids=["parallel", "series"])
def test_replacements_at_the_same_time_take_the_units_down_together(parallel):
    # Instant repair: each unit is down only for its replacements, at the
    # same times as the other's, so the pair is down for them whether in
    # parallel or in series; averaging each unit's availability first would
    # give 1 - (d / T)^2 or ((T - d) / T)^2.
    T, d = 100.0, 4.0
    spec = component(E([0.01]), "instant", T, FIXED([d]))
    rbd = pair(spec, dict(spec), parallel)
    assert rbd.mean_availability() == pytest.approx((T - d) / T, abs=1e-6)
    failures, planned = _long_run._outage_frequencies(rbd)
    assert planned == pytest.approx(1.0 / T, rel=1e-6)
    if parallel:
        # One unit failing while the other is up takes nothing down.
        assert failures == pytest.approx(0.0, abs=1e-12)


#: How two units' replacements take, and the means of the shorter and the
#: longer of the two by hand.
TOGETHER = {
    # A small part of a cell of the grid over an interval.
    "fixed, short": (FIXED([0.3]), FIXED([0.3]), 0.3, 0.3),
    "fixed": (FIXED([2.0]), FIXED([5.0]), 2.0, 5.0),
    # Of independent exponential times of mean m: m / 2 and 3 m / 2.
    "spread": (E([0.2]), E([0.2]), 2.5, 7.5),
    "spread, short": (E([10.0]), E([10.0]), 0.05, 0.15),
    "one of each": (
        FIXED([4.0]),
        E([0.2]),
        -5.0 * math.expm1(-0.8),
        4.0 + 5.0 * math.exp(-0.8),
    ),
}


@pytest.mark.parametrize("name", TOGETHER)
@pytest.mark.parametrize("policy", ["block", "condition"])
@pytest.mark.parametrize("interval", [1000.0, 8760.0])
def test_units_replaced_together_are_back_when_each_is_done(
    name, policy, interval
):
    # Units that all but never fail, replaced at the same times: in
    # parallel the pair is down until the first is back, in series until
    # both are, however short that is against the grid over an interval.
    first, second, shorter, longer = TOGETHER[name]
    specs = [
        component(E([1e-15]), E([1.0]), interval, takes)
        for takes in (first, second)
    ]
    for spec in specs:
        spec["preventive"]["policy"] = policy
        if policy == "condition":  # replaced at every inspection
            spec["preventive"]["threshold"] = 1e-15
    for parallel, down in ((True, shorter), (False, longer)):
        rbd = pair(*specs, parallel)
        unavailability = rbd.mean_unavailability()
        assert unavailability == pytest.approx(down / interval, rel=1e-6)
        effect = rbd.maintenance_effect()
        assert effect.system_planned_downtime == pytest.approx(
            down / interval, rel=1e-6
        )
        assert effect.system_unplanned_downtime == pytest.approx(0, abs=1e-12)


def test_replacements_every_other_interval():
    # In parallel, replaced every T and every 2T: down together only at
    # the even block times.
    T, d = 100.0, 4.0
    rbd = pair(
        component(E([0.01]), "instant", T, FIXED([d])),
        component(E([0.01]), "instant", 2 * T, FIXED([d])),
    )
    assert rbd.mean_availability() == pytest.approx(
        1.0 - d / (2 * T), abs=1e-6
    )
    _, planned = _long_run._outage_frequencies(rbd)
    assert planned == pytest.approx(1.0 / (2 * T), rel=1e-6)


def test_a_synchronised_pair_matches_the_simulation():
    spec = component(W([1000, 2.5]), LN([3.0, 0.5]), 580.0, W([8, 3]))
    rbd = pair(spec, dict(spec))
    naive = rbd.node_availability()
    exact = rbd.mean_availability()
    # The pair is down whenever both are replaced: far from 1 - q_a q_b.
    assert exact < 1.0 - (1.0 - naive["a"]) * (1.0 - naive["b"]) - 0.005
    result = rbd.availability(
        t_simulation=100_000.0, mc_samples=20, seed=6, control_variate=False
    )
    window = result.mean_availability_interval()
    assert abs(exact - window.estimate) < 4 * window.standard_error
    t = result.n_simulations * result.time_simulated_to
    _, planned = _long_run._outage_frequencies(rbd)
    assert result.system_planned_outages / t == pytest.approx(
        planned, rel=0.02
    )


def test_importance_and_allocation_run_on_the_calendar():
    spec = component(
        W([1000, 2.5]),
        LN([3.0, 0.5]),
        580.0,
        W([8, 3]),
        acquisition_cost=100.0,
    )
    rbd = pair(spec, dict(spec), parallel=False)
    birnbaum = rbd.birnbaum_importance()
    assert birnbaum["a"] == pytest.approx(birnbaum["b"], rel=1e-9)
    assert 0.0 < birnbaum["a"] < 1.0
    # Copies of a block-replaced unit are replaced together: a second copy
    # of each helps against failures, not against the replacements.
    design = rbd.allocate_redundancy(8760.0, min_availability=0.97)
    assert design.availability >= 0.97


# -- What the exact values do not cover ---------------------------------------


@pytest.mark.parametrize(
    "life, repair, match",
    [
        (W([100, 2], f0=0.1), E([0.1]), "dead on arrival"),
        (W([100, 2]), E([0.1], lfp_p=0.9), "never end"),
    ],
    ids=["dead on arrival", "endless repairs"],
)
def test_models_it_does_not_cover(life, repair, match):
    rbd = alone(component(life, repair, 50.0))
    with pytest.raises(NotImplementedError, match=match):
        rbd.mean_availability()


def test_a_nested_rbd_on_the_same_calendar():
    inner = alone(component(W([100, 2]), E([0.2]), 50.0))
    outer = RepairableRBD(
        [("s", "n"), ("n", "c"), ("c", "t")],
        {"n": inner, "c": component(W([100, 2]), E([0.2]), 50.0)},
    )
    with pytest.raises(NotImplementedError, match="block replacement"):
        outer.mean_availability()


def test_repairs_under_way_at_a_date_end_all_through_a_step():
    # A unit with no memory, mended in about 100 h and replaced in no time
    # every 14,508 h: a step of the grid is 7 h, in which its repairs do not
    # end at the grid's points alone. It is down as one never replaced is.
    fails, mends, every = 0.00048, 0.00979, 14_508.0
    unit = {
        "reliability": surv.Exponential.from_params([fails]),
        "repairability": surv.Exponential.from_params([mends]),
        "preventive": {
            "policy": "block",
            "interval": every,
            "duration": "instant",
        },
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    t = every + np.array([20.0, 50.0, 100.0, 200.0, 400.0, 1000.0])
    never = fails / (fails + mends) * -np.expm1(-(fails + mends) * t)
    np.testing.assert_allclose(rbd.point_unavailability(t), never, rtol=5e-7)
