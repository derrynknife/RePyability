"""A component's own delay before its repair starts (a spec's
``"repair_delay"``, UC-131 of ``repyability/maintenance/README.md``): the
delay and the repair as one time, against closed forms; the exact methods,
against a repair with the delay in it and against chains with the delay as a
state; the simulation against both; a crew asked for once the delay is over;
and what takes, saves and refuses a delay."""

import json
import math

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from scipy.linalg import expm

from repyability import NodeState, NonRepairableRBD, RepairableRBD
from repyability.maintenance import AgePolicy, UnitPlan
from repyability.rbd._repair_delay import DelayedRepair, time_down

PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
E = surv.Exponential.from_params
G = surv.Gamma.from_params
L = surv.LogNormal.from_params
W = surv.Weibull.from_params


def fixed(time):
    return surv.ExactEventTime.from_params([time])


def some_wait(share, time):
    """No delay for a ``share`` of the failures, ``time`` for the others."""
    return surv.MixtureModel.from_params(
        surv.ExactEventTime, [[0.0], [time]], [share, 1.0 - share]
    )


def one(life=E([0.01]), takes=E([0.5]), delay=None, **more):
    """A component on its own, of a life of 100 hours, whose repair
    ``takes`` 2."""
    spec = {
        "reliability": life,
        "repairability": takes,
        "repair_delay": delay,
        **more,
    }
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


def pair(a, b, crews=None, edges=PARALLEL):
    return RepairableRBD(edges, {"a": a, "b": b}, repair_crews=crews)


def down_over(rates, down, t=1500.0):
    """The mean time a Markov chain from its first state spends in the
    states ``down``, by a trapezium's rule every half hour."""
    step = expm(np.asarray(rates) * 0.5)
    chances = np.zeros(len(step))
    chances[0] = 1.0
    out = []
    for _ in range(int(2 * t) + 1):
        out.append(chances[down].sum())
        chances = chances @ step
    return float(np.trapezoid(out, dx=0.5))


# ---------------------------------------------------------------------------
# The two as one time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [2.0, 0.025, 0.025 * (1 + 1e-9), 1e-4])
def test_two_exponentials_keep_their_digits_on_both_sides(rate):
    mpmath = pytest.importorskip("mpmath")
    # Rates 1/20 and another (twice ``rate``, by a hazard ratio), far apart,
    # the same or nearly: worked out to 60 digits.
    delay, repair = E([0.05]), E([rate], hr=2.0)
    total = time_down(delay, repair)
    x = np.array([1e-4, 0.01, 0.5, 2.0, 20.0, 100.0, 400.0])
    right: dict = {"sf": [], "ff": [], "df": []}
    with mpmath.workdps(60):
        d, r = mpmath.mpf(0.05), 2 * mpmath.mpf(rate)
        for v in map(mpmath.mpf, x):
            slow, fast = mpmath.exp(-d * v), mpmath.exp(-r * v)
            over = (slow - fast) / (r - d) if r != d else v * slow
            right["sf"].append(float(slow + d * over))
            right["ff"].append(float(1 - slow - d * over))
            right["df"].append(float(d * r * over))
    for name, values in right.items():
        np.testing.assert_allclose(getattr(total, name)(x), values, rtol=1e-9)
    assert total.mean() == pytest.approx(20.0 + 0.5 / rate, rel=1e-12)
    early = np.array([1e-9, 1e-4, 0.1, 0.5])
    np.testing.assert_allclose(total.ff(total.qf(early)), early, rtol=1e-6)
    late = np.array([0.5, 0.9, 1 - 1e-6])
    np.testing.assert_allclose(total.sf(total.qf(late)), 1 - late, rtol=1e-6)


def test_a_fixed_delay_only_shifts_the_repair():
    repair = L([1.0, 0.8])
    total = time_down(fixed(24.0), repair)
    x = np.array([24.1, 25.0, 30.0, 100.0])
    for name in ("ff", "sf", "df"):
        after = getattr(repair, name)(x - 24.0)
        np.testing.assert_array_equal(getattr(total, name)(x), after)
    assert total.ff([0.0, 23.9, 24.0]).tolist() == [0.0, 0.0, 0.0]
    assert total.sf([0.0, 23.9, 24.0]).tolist() == [1.0, 1.0, 1.0]
    assert total.mean() == pytest.approx(24.0 + repair.mean(), rel=1e-12)
    # What is left of one that has lasted 26 hours is the repair's, 2 hours
    # in, and of one that has lasted 5 all but the 5.
    left = total.aged(26.0, 0.3)
    assert repair.sf(2.0 + left) == pytest.approx(0.3 * repair.sf(2.0))
    assert total.aged(5.0, 0.3) == pytest.approx(19.0 + repair.qf(0.7))


def test_a_share_of_the_failures_wait_and_other_shapes():
    # 8 failures in 10 are repaired at once, the others after 48 hours: a
    # mixture of fixed delays, and a delay of a spread for 3 in 10.
    x = np.array([1e-3, 0.5, 47.9, 48.01, 50.0, 60.0])
    total = time_down(some_wait(0.8, 48.0), E([2.0]))
    late = np.where(x < 48.0, 1.0, np.exp(-2.0 * (x - 48.0)))
    sf = 0.8 * np.exp(-2.0 * x) + 0.2 * late
    np.testing.assert_allclose(total.sf(x), sf, rtol=1e-14)
    assert total.mean() == pytest.approx(0.2 * 48.0 + 0.5, rel=1e-12)

    total = time_down(E([0.05], f0=0.7), E([2.0]))
    both = (2.0 * np.exp(-0.05 * x) - 0.05 * np.exp(-2.0 * x)) / 1.95
    sf = 0.7 * np.exp(-2.0 * x) + 0.3 * both
    np.testing.assert_allclose(total.sf(x), sf, rtol=2e-5)

    # A delay and a repair of any other shapes, by quadrature: two gammas of
    # one rate, whose sum is a gamma of their shapes'.
    total = time_down(G([0.3, 2.0]), G([5.0, 2.0]))
    x = np.array([0.01, 0.5, 2.0, 6.0, 15.0])
    for name in ("ff", "sf"):
        right = getattr(G([5.3, 2.0]), name)(x)
        np.testing.assert_allclose(getattr(total, name)(x), right, rtol=2e-5)

    # With a fixed repair it is one of two times, which has no density.
    total = time_down(some_wait(0.8, 48.0), fixed(2.0))
    assert total.sf([1.0, 2.0, 49.0, 50.0]) == pytest.approx([1, 0.2, 0.2, 0])
    assert total.qf([0.79, 0.81]) == pytest.approx([2.0, 50.0])
    with pytest.raises(NotImplementedError, match="have no density"):
        total.df([1.0])


def test_what_needs_no_sum_is_no_sum():
    delay, repair = E([0.1]), E([0.5])
    assert time_down(None, repair) is repair
    assert time_down(fixed(0.0), repair) is repair
    assert time_down(delay, fixed(0.0)) is delay
    both = time_down(fixed(24.0), fixed(2.0))
    assert both is time_down(fixed(20.0), fixed(6.0))
    assert both.mean() == 26.0
    # One pair of models is one time down, which alike components share.
    total = time_down(delay, repair)
    assert isinstance(total, DelayedRepair)
    assert time_down(delay, repair) is total


def test_its_draws_are_its_distribution_s():
    total = time_down(L([2.0, 0.5]), W([3.0, 1.5]))
    np.random.seed(3)
    assert stats.kstest(total.random(5_000), total.ff).pvalue > 0.01


# ---------------------------------------------------------------------------
# The exact methods
# ---------------------------------------------------------------------------

#: What the unit is, beside its life of 100 hours and its repair.
KINDS = {
    "repaired": {},
    "age replaced": {"preventive": {"interval": 60.0, "duration": fixed(3.0)}},
    "block replaced": {
        "preventive": {
            "interval": 80.0,
            "policy": "block",
            "duration": fixed(3.0),
        }
    },
    "on condition": {
        "preventive": {
            "interval": 40.0,
            "policy": "condition",
            "threshold": 0.2,
            "inspection_cost": 1.0,
        }
    },
    "tested": {"inspection": {"interval": 50.0}},
    "tested off line": {
        "inspection": {"interval": 50.0, "duration": fixed(2.0)}
    },
    "minimally repaired": {
        "repair": {"model": "kijima1", "q": 1.0},
        "replace_after": 3,
    },
}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_fixed_delay_is_an_offset_of_the_repair(kind):
    # surpyval's own offset of the repair time, 12 hours, in every method:
    # the two diagrams are one.
    life, more = W([100.0, 2.0]), {"repair_cost": 5.0, **KINDS[kind]}
    late = one(life, W([3.0, 1.5]), 12.0, **more)
    right = one(life, W([3.0, 1.5], gamma=12.0), **more)
    assert late.mean_unavailability() == pytest.approx(
        right.mean_unavailability(), rel=1e-9
    )
    assert late.system_failure_frequency() == pytest.approx(
        right.system_failure_frequency(), rel=1e-9
    )
    if kind == "minimally repaired":
        return  # its values over time are simulated
    x = [1.0, 13.0, 55.0, 120.0, 400.0]
    np.testing.assert_allclose(
        late.point_availability(x), right.point_availability(x), rtol=1e-9
    )
    events, expected = (r.expected_events(400.0) for r in (late, right))
    assert events.system_downtime == pytest.approx(
        expected.system_downtime, rel=1e-9
    )
    assert late.expected_cost(400.0).total == pytest.approx(
        right.expected_cost(400.0).total, rel=1e-9
    )


def test_over_time_against_the_chain_with_the_delay_as_a_state():
    # Up, waiting and under repair, all exponential.
    rates = np.array(
        [[-0.02, 0.02, 0.0], [0.0, -0.05, 0.05], [2.0, 0.0, -2.0]]
    )
    rbd = one(E([0.02]), E([2.0]), E([0.05]))
    x = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
    right = np.array([expm(rates * t)[0, 0] for t in x])
    np.testing.assert_allclose(rbd.point_availability(x), right, rtol=1e-6)
    assert rbd.mean_availability() == pytest.approx(50 / 70.5, rel=1e-9)
    assert rbd.mean_down_time() == pytest.approx(20.5, rel=1e-9)


def test_a_pair_apart_and_a_nested_one():
    # Independent, so each is down for 30 and 12 hours in every 130 and 112.
    both = pair(
        {
            "reliability": E([0.01]),
            "repairability": E([0.1]),
            "repair_delay": 20.0,
        },
        {
            "reliability": E([0.01]),
            "repairability": "instant",
            "repair_delay": L([math.log(12.0) - 0.125, 0.5]),
        },
    )
    right = (30 / 130) * (12 / 112)
    assert both.mean_unavailability() == pytest.approx(right, rel=1e-9)
    nested = RepairableRBD([("in", "x"), ("x", "out")], {"x": both})
    assert nested.mean_unavailability() == pytest.approx(right, rel=1e-9)


def test_two_units_apart_in_their_delay_or_their_repair_are_not_alike():
    # Two in parallel are both down with the product of their own chances,
    # though everything else about them is the same.
    life, short, long = W([100.0, 2.0]), W([5.0, 2.0]), W([500.0, 2.0])
    first = one(life, short, short).components["a"]
    for takes, delay in ((short, long), (long, short)):
        both = pair(
            {
                "reliability": life,
                "repairability": short,
                "repair_delay": short,
            },
            {
                "reliability": life,
                "repairability": takes,
                "repair_delay": delay,
            },
        )
        apart = one(life, short, short), one(life, takes, delay)
        right = np.prod([rbd.point_unavailability(200.0) for rbd in apart])
        assert both.point_unavailability(200.0) == pytest.approx(
            right, rel=1e-9
        )
        other = apart[1].components["a"]
        assert not NonRepairableRBD._same_model(
            first.time_to_replace, other.time_to_replace
        )
    # (Made apart but of equal models, they are alike, and share a curve.)
    again = one(life, W([5.0, 2.0]), W([5.0, 2.0])).components["a"]
    assert again.time_to_replace is not first.time_to_replace
    assert NonRepairableRBD._same_model(
        first.time_to_replace, again.time_to_replace
    )


def test_a_state_part_way_through_a_delay():
    # Down for 5 of the 20 hours, so work starts in 15 and takes 2 more on
    # average; its next failure is far off.
    rbd = one(E([1e-9]), E([0.5]), 20.0)
    state = {"a": NodeState(alive=False, down_for=5.0)}
    x = np.array([10.0, 14.9, 16.0, 18.0])
    np.testing.assert_allclose(
        rbd.point_availability(x, state=state),
        [0.0, 0.0, -math.expm1(-0.5), -math.expm1(-1.5)],
        atol=1e-6,
    )
    # Down for 21, it is under repair, and an exponential one forgets how
    # long.
    later = rbd.expected_events(
        40.0, state={"a": NodeState(alive=False, down_for=21.0)}
    )
    assert later.system_downtime == pytest.approx(2.0, rel=1e-6)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_value_depends_on_the_unit_of_time(unit):
    def built(scale):
        return one(
            W([100.0 * scale, 2.0]),
            L([math.log(3.0 * scale), 0.5]),
            L([math.log(10.0 * scale), 0.7]),
        )

    one_unit, other = built(1.0), built(unit)
    x = np.array([5.0, 50.0, 300.0])
    np.testing.assert_allclose(
        other.point_availability(x * unit),
        one_unit.point_availability(x),
        rtol=1e-7,
    )


# ---------------------------------------------------------------------------
# The simulation
# ---------------------------------------------------------------------------


def errors_apart(rbd, exact, t=1500.0, seed=1, **more):
    """How many standard errors a simulated mean downtime is from the
    ``exact``."""
    run = rbd.availability(
        t, mc_samples=1_000, seed=seed, control_variate=False, **more
    )
    interval = run.mean_availability_interval()
    error = (interval.upper - interval.lower) / 2 / stats.norm.ppf(0.975)
    return (1 - run.sample_mean_availability - exact / t) / error


@pytest.mark.parametrize(
    "delay, repair",
    [
        (E([0.05]), E([0.5])),
        (some_wait(0.8, 48.0), L([1.0, 0.5])),
        (E([0.05], f0=0.7), fixed(5.0)),
        (30.0, "instant"),
    ],
)
def test_the_simulation_against_the_exact_values(delay, repair):
    rbd = one(W([200.0, 1.5]), repair, delay)
    exact = rbd.expected_events(1500.0).system_downtime
    assert abs(errors_apart(rbd, exact)) < 4


def test_a_simulated_fixed_delay_is_the_offset_repair_draw_for_draw():
    runs = [
        rbd.simulate_timelines(1000.0, mc_samples=20, seed=5).components["a"]
        for rbd in (
            one(W([100.0, 2.0]), W([3.0, 1.5]), 12.0),
            one(W([100.0, 2.0]), W([3.0, 1.5], gamma=12.0)),
        )
    ]
    for late, right in zip(*runs):
        assert len(right.changes) > 10
        np.testing.assert_allclose(late.changes, right.changes, rtol=1e-12)


def test_each_unit_of_a_standby_pair_waits():
    # Units of 100 hours, a repair of 5 after a delay of 10 on average: the
    # pair's chain by the numbers of its units waiting and under repair, one
    # unit operating while either is up and the other, cold, waiting too.
    lam, delay, repair = 0.01, 0.1, 0.2
    states = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    rates = np.zeros((6, 6))
    for i, (w, r) in enumerate(states):
        moves = {
            (w + 1, r): lam if w + r < 2 else 0.0,
            (w - 1, r + 1): w * delay,
            (w, r - 1): r * repair,
        }
        for to, rate in moves.items():
            if rate:
                rates[i, states.index(to)] += rate
                rates[i, i] -= rate
    exact = down_over(rates, slice(3, None))
    rbd = one(E([lam]), E([repair]), E([delay]), standby={"units": 2})
    assert abs(errors_apart(rbd, exact)) < 4


# ---------------------------------------------------------------------------
# The repair crews
# ---------------------------------------------------------------------------


def test_a_crew_is_asked_for_once_the_delay_is_over():
    # One crew. a fails at 10 and waits 5 hours; b fails at 12 and is under
    # repair until 18, a crew being free; a asks at 15, waits for the crew
    # until 18 and is back at 21. Had its delay held the crew, b would have
    # waited until 18 to start.
    rbd = pair(
        {
            "reliability": fixed(10.0),
            "repairability": fixed(3.0),
            "repair_delay": 5.0,
        },
        {"reliability": fixed(12.0), "repairability": fixed(6.0)},
        crews=1,
    )
    run = rbd.simulate_timelines(22.0, mc_samples=1, seed=0)
    assert run.components["a"][0].changes.tolist() == [10.0, 21.0]
    assert run.components["b"][0].changes.tolist() == [12.0, 18.0]


def test_one_crew_against_the_chain_of_waits_and_repairs():
    # Two alike units, each up (u), waiting out its delay (d), under repair
    # (r) or asking while the crew is busy (q).
    lam, delay, repair = 0.01, 0.1, 0.125
    states = ["uu", "ud", "du", "ur", "ru", "dd", "dr", "rd", "rq", "qr"]
    rates = np.zeros((len(states),) * 2)
    for i, state in enumerate(states):
        for k, unit in enumerate(state):
            other = state[1 - k]
            if unit == "q":
                continue  # its repair starts as the other's ends
            to, rate = {
                "u": ("d", lam),
                "d": ("q" if other == "r" else "r", delay),
                "r": ("u", repair),
            }[unit]
            other = "r" if (unit, other) == ("r", "q") else other
            j = states.index(to + other if k == 0 else other + to)
            rates[i, j] += rate
            rates[i, i] -= rate
    exact = down_over(rates, slice(5, None))
    spec = {
        "reliability": E([lam]),
        "repairability": E([repair]),
        "repair_delay": E([delay]),
    }
    assert abs(errors_apart(pair(spec, dict(spec), 1), exact)) < 4
    # With a crew each no job waits for one, and every draw is as it is
    # without a limit.
    free, two = (
        pair(spec, dict(spec), crews).availability(
            500.0, mc_samples=50, seed=2, control_variate=False
        )
        for crews in (None, 2)
    )
    assert free.sample_mean_availability == two.sample_mean_availability


def test_a_delay_changes_no_other_draw():
    # Each draw has a stream of its own, so b's history is the same whether
    # or not a's repairs wait.
    def b_s(delay):
        rbd = pair(
            {
                "reliability": E([0.01]),
                "repairability": E([0.5]),
                "repair_delay": delay,
            },
            {"reliability": E([0.02]), "repairability": E([0.1])},
            edges=SERIES,
        )
        run = rbd.simulate_timelines(1000.0, mc_samples=5, seed=9)
        return [history.changes.tolist() for history in run.components["b"]]

    assert b_s(None) == b_s(E([0.1]))


def test_the_crews_of_a_nested_diagram():
    # A nested diagram's crews are its own: its histories are those of the
    # diagram on its own but for the streams' names, so its mean downtime is
    # that of the pair by hand above.
    spec = {
        "reliability": E([0.01]),
        "repairability": E([0.125]),
        "repair_delay": E([0.1]),
    }
    inner = pair(spec, dict(spec), 1)
    outer = RepairableRBD([("in", "x"), ("x", "out")], {"x": inner})
    alone = inner.availability(
        1500.0, mc_samples=1_000, seed=3, control_variate=False
    )
    exact = 1500.0 * (1 - alone.sample_mean_availability)
    assert abs(errors_apart(outer, exact, seed=4)) < 6


# ---------------------------------------------------------------------------
# What takes, saves and refuses a delay
# ---------------------------------------------------------------------------


def test_a_delay_is_a_lever():
    # The availability is 100 / (102 + D), so its derivative in the delay D
    # is -100 / (102 + D)^2.
    rbd = one(delay=20.0)
    levers = {lever.name: lever for lever in rbd.levers()}
    assert levers["repair_delay"].value == 20.0
    assert rbd.parameter_sensitivity()["a"]["repair_delay"] == pytest.approx(
        -100.0 / 122.0**2, rel=1e-5
    )
    moved = rbd.with_levers({("a", "repair_delay"): 10.0})
    assert moved.mean_availability() == pytest.approx(100 / 112, rel=1e-9)
    # A spread one's levers are its parameters: here at a rate of 1/20.
    spread = one(delay=E([0.05]))
    slope = spread.parameter_sensitivity()["a"]["repair_delay.failure_rate"]
    assert slope == pytest.approx(100.0 / 122.0**2 * 20.0**2, rel=1e-5)


@pytest.mark.parametrize(
    "delay",
    [
        24,
        "instant",
        E([0.1]),
        L([1.0, 0.5]),
        some_wait(0.8, 48.0),
        E([0.1], f0=0.5),
    ],
)
@pytest.mark.parametrize("repair", ["instant", E([0.2]), fixed(4.0)])
def test_it_is_saved_and_read_back(delay, repair):
    rbd = one(takes=repair, delay=delay)
    text = rbd.to_json()
    back = RepairableRBD.from_json(text)
    assert back.to_json() == text
    assert back.mean_unavailability() == rbd.mean_unavailability()


def test_a_release_without_delays_refuses_the_saved_form():
    # It is saved in place of the repair time, as a kind of model such a
    # release does not know, so none reads it as a diagram with no delay.
    saved = json.loads(one(delay=24.0).to_json())
    repair = saved["components"][0]["component"]["repairability"]
    assert repair["kind"] == "delayed_repair"
    assert set(repair) == {"kind", "delay", "repair"}


def test_a_plan_has_one():
    plan = UnitPlan(
        W([1000.0, 2.0]),
        E([0.2]),
        tasks=(AgePolicy(500.0),),
        repair_delay=24.0,
    )
    assert plan.spec()["repair_delay"] == 24.0
    assert UnitPlan.from_spec(plan.spec()) == plan
    again = UnitPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert again.repair_delay == 24.0
    asked, right = (
        r.mean_unavailability()
        for r in (
            plan.diagram(),
            one(
                W([1000.0, 2.0]),
                E([0.2], gamma=24.0),
                preventive={"interval": 500.0},
            ),
        )
    )
    assert asked == pytest.approx(right, rel=1e-9)


@pytest.mark.parametrize(
    "delay, error, message",
    [
        (-1.0, ValueError, "repair_delay"),
        (math.nan, ValueError, "repair_delay"),
        ("soon", ValueError, "repair_delay"),
        (True, ValueError, "repair_delay"),
        (surv.Weibull, TypeError, "repair_delay"),
        (
            surv.FixedEventProbability.from_params(0.1),
            ValueError,
            "not a time",
        ),
        (E([0.1], lfp_p=0.5), NotImplementedError, "never ends"),
        (surv.KaplanMeier.fit([1.0, 2.0, 3.0]), ValueError, "non-parametric"),
    ],
)
def test_what_is_no_delay_is_refused(delay, error, message):
    with pytest.raises(error, match=message):
        one(delay=delay)


def changes_from(state, a, b, t=20.0, **more):
    """When each of a pair in series, with a crew between them, changes in
    one simulation from ``state``."""
    rbd = pair(a, b, 1, SERIES)
    run = rbd.simulate_timelines(t, 1, seed=1, state=state, **more)
    return {n: run.components[n][0].changes.tolist() for n in "ab"}


def test_one_down_at_the_start_asks_for_its_crew_once_its_delay_is_over():
    # The crew mends b as it fails, at 1, 5 and 9, until a asks at 10: it
    # has a from 12 to 14, and b, down again at 13, from then to 17. (Held
    # by a from 0, it left b down until 12.)
    a = {
        "reliability": fixed(1000.0),
        "repairability": fixed(2.0),
        "repair_delay": 10.0,
    }
    b = {"reliability": fixed(1.0), "repairability": fixed(3.0)}
    each = {
        "a": [14.0],
        "b": [1.0, 4.0, 5.0, 8.0, 9.0, 12.0, 13.0, 17.0, 18.0],
    }
    assert changes_from({"a": NodeState(alive=False)}, a, b) == each


@pytest.mark.parametrize(
    "waits, back",
    [
        ((10.0, 5.0), (13.0, 8.0)),
        ((6.0, 5.0), (11.0, 8.0)),
        ((5.0, 6.0), (8.0, 11.0)),
        # Together: the diagram's first.
        ((5.0, 5.0), (8.0, 11.0)),
        # One is only sent for after the end.
        ((25.0, 5.0), (None, 8.0)),
    ],
)
def test_those_down_at_the_start_are_mended_as_their_delays_end(waits, back):
    # More of them than crews: none has one yet.
    a, b = (
        {
            "reliability": fixed(1000.0),
            "repairability": fixed(3.0),
            "repair_delay": wait,
        }
        for wait in waits
    )
    down = NodeState(alive=False)
    found = changes_from({"a": down, "b": down}, a, b)
    assert found == {
        name: [] if t is None else [t] for name, t in zip("ab", back)
    }


def test_one_that_may_not_start_waits_for_its_delay_and_then_the_crew():
    # Two in parallel and a crew, every time exponential: up, waiting out a
    # delay, asking for the crew ("q") or being mended ("r"). The first
    # starts with a chance of 0.4, the second has just failed.
    lam, delay, repair, starts, t = 0.02, 0.05, 0.1, 0.4, 60.0
    states = [
        x + y for x in "udqr" for y in "udqr" if x + y not in ("qq", "rr")
    ]
    # One waits for the crew only while the other has it.
    states = [s for s in states if "q" not in s or "r" in s]
    rates = np.zeros((len(states),) * 2)
    for i, state in enumerate(states):
        for k in (0, 1):
            unit, other = state[k], state[1 - k]
            if unit == "q":
                continue  # its repair starts as the other's ends
            to, rate = {
                "u": ("d", lam),
                "d": ("q" if other == "r" else "r", delay),
                "r": ("u", repair),
            }[unit]
            other = "r" if (unit, other) == ("r", "q") else other
            j = states.index(to + other if k == 0 else other + to)
            rates[i, j] += rate
            rates[i, i] -= rate
    chances = np.zeros(len(states))
    chances[states.index("ud")] = starts
    chances[states.index("dd")] = 1 - starts
    down = np.array(["u" not in state for state in states], dtype=float)
    # The time down is one state more, which each that is down adds to.
    wider = np.zeros((len(states) + 1,) * 2)
    wider[:-1, :-1], wider[:-1, -1] = rates, down
    exact = float(np.r_[chances, 0.0] @ expm(wider * t)[:, -1])
    spec = {
        "reliability": E([lam]),
        "repairability": E([repair]),
        "repair_delay": E([delay]),
    }
    state = {
        "a": NodeState(start_probability=starts),
        "b": NodeState(alive=False),
    }
    rbd = pair(spec, dict(spec), 1)
    assert abs(errors_apart(rbd, exact, t=t, state=state)) < 4


def test_what_a_limited_crew_s_queue_does_not_follow_is_refused():
    waits = {
        "reliability": E([0.01]),
        "repairability": E([0.5]),
        "repair_delay": 5.0,
    }
    other = {"reliability": E([0.01]), "repairability": E([0.5])}
    tested = {**waits, "inspection": {"interval": 50.0, "duration": 2.0}}
    with pytest.raises(NotImplementedError, match="its tests take time"):
        pair(tested, other, 1)
    rbd = pair(waits, other, 1)
    with pytest.raises(NotImplementedError, match="one after|no place for"):
        rbd.mean_availability()
    with pytest.raises(NotImplementedError, match="stepping a simulation"):
        rbd.initialize_event_queue(100.0)
    with pytest.raises(NotImplementedError, match="repair_delay.*down_for at"):
        rbd.availability(
            100.0,
            mc_samples=5,
            seed=1,
            state={"a": NodeState(alive=False, down_for=1.0)},
        )
