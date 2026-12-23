"""Common-cause groups whose members' tests and repairs take time (#220).

A member's level in its group's chain may then be off line for a test
while working (where it neither ages nor is struck), under a test while
failed, or under repair: a test or repair of a fixed length ends a fixed
time after its test, one of an exponential length at a rate, and a test
that falls in a member's own test or repair is not done, as in the
simulation. Checked against the members' own model when no cause is shared
(beta = 0, where they are independent: each a renewal cycle followed test
by test, #159), IEC 61508-6's 1oo2 formula, and the simulation, which
strikes the causes itself.
"""

import numpy as np
import pytest
from surpyval import ExactEventTime, Exponential, Weibull

from repyability import BetaFactor, CCFGroup, NodeState, RepairableRBD
from repyability.rbd import _ccf_groups, _long_run
from repyability.rbd import routes as r
from repyability.tests.accuracy.chain import Chain

E, X, W = (
    Exponential.from_params,
    ExactEventTime.from_params,
    Weibull.from_params,
)
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def inspected(rate, interval, repair, test=None, **more):
    inspection = {"interval": interval, **more}
    if test is not None:
        inspection["duration"] = test
    return {
        "reliability": E([rate]),
        "repairability": repair,
        "inspection": inspection,
    }


TIMINGS = {
    "fixed repair": {"repair": X([8.0])},
    "exponential repair": {"repair": E([1 / 8.0])},
    "fixed test and repair": {"repair": X([8.0]), "test": X([2.0])},
    "fixed test, instant repair": {"repair": "instant", "test": X([3.0])},
    "exponential test and repair": {"repair": E([1 / 8.0]), "test": E([0.5])},
    "fixed test, exponential repair": {
        "repair": E([1 / 8.0]),
        "test": X([2.0]),
    },
}


def pair(beta, timing, rate=3e-4, interval=500.0, **more):
    """Two members tested at different times, in parallel; a group of the
    two unless ``beta`` is None."""
    a = inspected(rate, interval, **timing, **more)
    b = inspected(rate, interval, offset=0.34 * interval, **timing, **more)
    groups = [] if beta is None else [CCFGroup(["a", "b"], BetaFactor(beta))]
    return RepairableRBD(PAIR, {"a": a, "b": b}, ccf_groups=groups)


@pytest.mark.parametrize("name", list(TIMINGS))
def test_no_shared_cause_is_the_independent_units(name):
    grouped, plain = pair(0.0, TIMINGS[name]), pair(None, TIMINGS[name])
    # To the members' own model's grid: the chain itself is exact.
    assert grouped.mean_unavailability() == pytest.approx(
        plain.mean_unavailability(), rel=3e-5
    )
    x = np.array([50.0, 400.0, 520.0, 3000.0])
    np.testing.assert_allclose(
        1.0 - grouped.point_availability(x),
        1.0 - plain.point_availability(x),
        rtol=2e-3,
    )


def test_no_shared_cause_with_tests_that_miss():
    timing = {"repair": X([8.0])}
    more = {"coverage": 0.7, "full_test": 1500.0}
    grouped = pair(0.0, timing, **more)
    plain = pair(None, timing, **more)
    assert grouped.mean_unavailability() == pytest.approx(
        plain.mean_unavailability(), rel=3e-5
    )


LASTING = {
    "exponential, five intervals": {"repair": E([1 / 2500.0])},
    "exponential test and repair": {"repair": E([1e-3]), "test": E([0.1])},
    "fixed, most of an interval": {"repair": X([490.0])},
}


@pytest.mark.parametrize("name", list(LASTING))
def test_repairs_that_last_with_no_shared_cause(name):
    # A member is not as new after its test: it may still be in a repair, or
    # be back from one for less time than if it had not failed. So what
    # happened many tests ago still shows, most where a repair outlasts the
    # interval, or takes most of it and the next failure is soon.
    grouped = pair(0.0, LASTING[name], rate=5e-3)
    plain = pair(None, LASTING[name], rate=5e-3)
    for value in ("mean_unavailability", "system_failure_frequency"):
        assert getattr(grouped, value)() == pytest.approx(
            getattr(plain, value)(), rel=3e-5
        ), value
    # From new, long before and long after it has settled.
    for stop in (900.0, 15000.0):
        assert grouped.mission_unavailability(stop) == pytest.approx(
            plain.mission_unavailability(stop), rel=3e-5
        ), stop


def members_followed(beta, rate, repair, start=("up", "up"), at=(100, 34)):
    """Two members in parallel as a chain (accuracy/chain.py) in steps of
    5, each up, waiting for its test (``at`` steps into an interval of 100)
    or in a repair of an exponential length."""

    def moves(state):
        up = [i for i in (0, 1) if state[i] == "up"]
        for struck, share in [(up, beta), *(([i], 1 - beta) for i in up)]:
            if struck:
                after = tuple(
                    "waits" if i in struck else state[i] for i in (0, 1)
                )
                failed = {"failures": 1.0} if "up" not in after else {}
                yield share * rate, after, failed
        for i in (0, 1):
            if state[i] == "repair":
                back = tuple("up" if j == i else state[j] for j in (0, 1))
                yield 1.0 / repair, back, {}

    def test(i):
        def found(state):
            waits = state[i] == "waits"
            yield 1.0, tuple(
                "repair" if waits and j == i else state[j] for j in (0, 1)
            ), {}

        return found

    chain = Chain(
        {start: 1.0},
        moves,
        lambda state: {} if "up" in state else {"down": 1.0},
        {i: test(i) for i in (0, 1)},
    )
    return chain, [(at[i], i) for i in (0, 1)]


@pytest.mark.parametrize("rate, repair", [(2e-4, 2500.0), (4e-3, 400.0)])
def test_repairs_that_last_with_a_shared_cause(rate, repair):
    # Two members tested at different times, against a chain of their
    # states: in the long run, and over time from new.
    rbd = pair(0.3, {"repair": E([1 / repair])}, rate=rate)
    chain, tests = members_followed(0.3, rate, repair)
    long_run = chain.long_run(5.0, 100, tests)
    assert rbd.mean_unavailability() == pytest.approx(
        long_run["down"], rel=1e-9
    )
    assert rbd.system_failure_frequency() == pytest.approx(
        long_run["failures"], rel=1e-9
    )
    intervals = [2, 5, 20, 80]
    over_time = chain.follow(
        [100 * n for n in intervals],
        5.0,
        [(100 * k + at, i) for k in range(80) for at, i in tests],
    )
    for n, down, failures in zip(
        intervals, over_time.count("down"), over_time.count("failures")
    ):
        stop = 500.0 * n
        assert rbd.mission_unavailability(stop) == pytest.approx(
            down / stop, rel=1e-8
        ), n
        assert rbd.expected_events(stop).system_failures == pytest.approx(
            failures, rel=1e-8
        ), n


@pytest.mark.parametrize("unit", [1 / 3, 0.7301, 1e-3])
@pytest.mark.parametrize("name", list(LASTING))
def test_the_interval_need_not_be_a_round_number(name, unit):
    # The same pair with its times in another unit, in which the tests'
    # times round differently: each test is still taken once, at its time.
    timing = LASTING[name]
    scaled = {}
    for what, model in timing.items():
        (length,) = model.params
        scaled[what] = (
            E([length / unit])
            if model.dist.name == "Exponential"
            else X([length * unit])
        )
    want = pair(0.3, timing, rate=5e-3)
    got = pair(0.3, scaled, rate=5e-3 / unit, interval=500.0 * unit)
    assert got.mean_unavailability() == pytest.approx(
        want.mean_unavailability(), rel=1e-10
    )
    for stop in (1700.0, 20000.0):
        assert got.mission_unavailability(stop * unit) == pytest.approx(
            want.mission_unavailability(stop), rel=1e-9
        )
        counted, right = (
            rbd.expected_events(at)
            for rbd, at in ((got, stop * unit), (want, stop))
        )
        for field in ("system_failures", "system_planned_outages"):
            assert getattr(counted, field) == pytest.approx(
                getattr(right, field), rel=1e-9
            ), field


def test_repairs_that_last_from_a_state_and_from_the_long_run():
    # One member in its repair at 0 and the other new, both tested every
    # 500 from then.
    unit = inspected(4e-3, 500.0, E([1 / 2500.0]))
    rbd = RepairableRBD(
        PAIR,
        {"a": unit, "b": unit},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.3))],
    )
    state = {
        "a": NodeState(alive=False, since_scheduled=0.0),
        "b": NodeState(age=0.0, since_scheduled=0.0),
    }
    chain, tests = members_followed(
        0.3, 4e-3, 2500.0, ("repair", "up"), (100, 100)
    )
    over_time = chain.follow(
        [300, 4000],
        5.0,
        [(100 * k + at, i) for k in range(40) for at, i in tests],
    )
    for stop, down in zip((1500.0, 20000.0), over_time.count("down")):
        assert rbd.mission_unavailability(stop, state=state) == pytest.approx(
            down / stop, rel=1e-8
        )
    # Started in its long run, every interval is the long run's.
    long_run = chain.long_run(5.0, 100, tests)["down"]
    for stop in (500.0, 1500.0):
        assert rbd.mission_unavailability(
            stop, state="stationary"
        ) == pytest.approx(long_run, rel=1e-8)


def test_the_issues_one_out_of_two():
    # IEC 61508-6 (B.3.2.2.2), for lambda T small: PFDavg =
    # 2 ((1 - beta) lambda)^2 t_CE t_GE + beta lambda (T / 2 + MRT), with
    # t_CE = T / 2 + MRT and t_GE = T / 3 + MRT.
    rate, interval, beta, mrt = 2e-6, 8760.0, 0.1, 8.0
    unit = inspected(rate, interval, X([mrt]))
    rbd = RepairableRBD(
        PAIR,
        {"a": unit, "b": unit},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(beta))],
    )
    t_ce, t_ge = interval / 2 + mrt, interval / 3 + mrt
    iec = 2 * ((1 - beta) * rate) ** 2 * t_ce * t_ge
    iec += beta * rate * (interval / 2 + mrt)
    pfd = rbd.mean_unavailability()
    assert pfd == pytest.approx(iec, rel=0.005)
    instant = inspected(rate, interval, "instant")
    no_mrt = RepairableRBD(
        PAIR,
        {"a": instant, "b": instant},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(beta))],
    ).mean_unavailability()
    # The repair keeps the pair down a little longer after each test.
    assert no_mrt < pfd < no_mrt * 1.01
    routes = rbd.analysis_routes()
    for name in ("mean_unavailability", "point_availability"):
        assert routes[name].route != r.REFUSED, name


@pytest.mark.parametrize(
    "name",
    [
        "fixed repair",
        "fixed test and repair",
        "exponential test and repair",
        "fixed test, exponential repair",
    ],
)
def test_the_simulation_agrees(name):
    rbd = pair(0.3, TIMINGS[name], rate=2e-3, interval=100.0)
    T, n = 2000.0, 4000
    result = rbd.availability(
        T, mc_samples=n, seed=7, control_variate=False, conditional=False
    )
    interval = result.mean_availability_interval()
    exact = rbd.mission_availability(T)
    assert abs(interval.estimate - exact) < 4.0 * interval.standard_error


def test_the_failure_frequency_with_repairs_that_take_time():
    # A repair after a test keeps a member down without a failure of the
    # system's own: the frequency counts the causes' and the nodes' rates
    # where they take the system down, as with instant repairs.
    rbd = pair(0.2, TIMINGS["fixed repair"], rate=2e-3, interval=100.0)
    T, n = 4000.0, 3000
    result = rbd.availability(
        T, mc_samples=n, seed=11, control_variate=False, conditional=False
    )
    failures = rbd.expected_failures(T)
    assert result.system_failures / n == pytest.approx(
        failures, abs=4.0 * np.sqrt(failures / n)
    )
    assert rbd.mean_time_between_failures() > 0.0


def test_planned_outages_at_tests_that_take_time():
    # #293: a test that takes time takes a working member off line, and
    # the system down if the other is down then: a planned outage, at the
    # tests' times on the calendar, from the groups' states just before
    # and just after each (the test starting is one of the chain's jumps).
    rbd = pair(
        0.2, TIMINGS["fixed test and repair"], rate=2e-3, interval=100.0
    )
    terms, planned = _long_run._outage_terms(rbd)
    failures = sum(term for _, term in terms)
    assert failures == pytest.approx(rbd.system_failure_frequency())
    T, n = 20000.0, 400
    result = rbd.availability(
        T, mc_samples=n, seed=5, control_variate=False, conditional=False
    )
    for exact, counts in (
        (failures, result.system_failures),
        (planned, result.system_planned_outages),
    ):
        total = float(np.sum(counts))
        assert total / (n * T) == pytest.approx(
            exact, abs=4.0 * np.sqrt(total) / (n * T)
        )
    # Mean up and down times take the planned outages with the failures.
    up = rbd.mean_availability()
    assert rbd.mean_up_time() == pytest.approx(up / (failures + planned))
    assert rbd.mean_down_time() == pytest.approx(
        (1.0 - up) / (failures + planned)
    )
    routes = rbd.analysis_routes()
    for name in ("system_failure_frequency", "mean_up_time", "mean_down_time"):
        assert routes[name].route != r.REFUSED, name


@pytest.mark.parametrize("block", [False, True])
def test_planned_outages_with_no_shared_cause_are_the_independent(block):
    # With no shared cause, the planned outages at the tests (and at a
    # block replacement that takes time, of a node outside the group) are
    # those of the independent members, which their own models give.
    def build(beta):
        timing = TIMINGS["fixed test, exponential repair"]
        a = inspected(3e-4, 500.0, **timing)
        b = inspected(3e-4, 500.0, offset=170.0, **timing)
        edges, components = PAIR, {"a": a, "b": b}
        if block:
            edges = [
                ("s", "a"),
                ("s", "b"),
                ("a", "c"),
                ("b", "c"),
                ("c", "t"),
            ]
            components["c"] = {
                "reliability": W([5000.0, 2.0]),
                "repairability": E([0.125]),
                "preventive": {
                    "interval": 250.0,
                    "policy": "block",
                    "duration": E([0.2]),
                },
            }
        groups = (
            [] if beta is None else [CCFGroup(["a", "b"], BetaFactor(beta))]
        )
        return RepairableRBD(edges, components, ccf_groups=groups)

    free, grouped = build(None), build(0.0)
    for name in ("system_failure_frequency", "mean_up_time", "mean_down_time"):
        assert getattr(grouped, name)() == pytest.approx(
            getattr(free, name)(), rel=3e-5
        ), name


def refusal(**timing):
    with pytest.raises(NotImplementedError) as error:
        pair(0.1, timing).mean_unavailability()
    message = str(error.value)
    assert "''" not in message
    assert "availability() or cost()" in message
    return message


def test_what_the_chain_does_not_take_says_what_to_do():
    # Tests and repairs of any length are taken (#106, see
    # test_ccf_general.py), but not ones that can run into the next test.
    assert "as long as its test interval" in refusal(repair=X([600.0]))
    long = refusal(repair=W([300.0, 2.0]))
    assert "as long as its test interval" in long
    assert "but for a chance below" in long
    # The routes say the same.
    rbd = pair(0.1, {"repair": W([300.0, 2.0])})
    route = rbd.analysis_routes()["mean_unavailability"]
    assert route.route == r.REFUSED
    assert "as long as its test interval" in route.reason


def test_copies_of_members_whose_repairs_take_time_are_refused():
    rbd = pair(0.1, TIMINGS["fixed repair"])
    group = rbd.ccf_groups[0]
    times, _ = _long_run._long_run_grid(rbd)
    with pytest.raises(NotImplementedError, match="copies of them"):
        _ccf_groups._group_states(rbd, group, times, counts=[2, 1])


def test_the_ends_of_tests_and_repairs_are_jumps_over_time():
    # A test of a fixed length ends, and a repair of one, at fixed times:
    # the system's availability jumps there, each jump split among what
    # changes then, and with the rates they make up its change.
    spec = {
        n: {
            "reliability": E([0.01]),
            "repairability": X([2.0]),
            "inspection": {
                "interval": 10.0,
                "offset": offset,
                "duration": X([1.0]),
            },
        }
        for n, offset in zip("ab", (0.0, 5.0))
    }
    spec["c"] = {"reliability": E([0.002]), "repairability": E([0.5])}
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        spec,
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.2))],
    )
    rate = rbd.availability_rate(23.0)
    # Tests at 0, 5, 10, ..., their ends 1 later and the repairs' 3 later.
    for end in (1.0, 3.0, 6.0, 8.0, 11.0, 13.0):
        assert end in rate.jump_times
    before = rbd.point_availability(np.nextafter(rate.jump_times, -np.inf))
    after = rbd.point_availability(rate.jump_times)
    np.testing.assert_allclose(rate.jumps, after - before, atol=1e-9)
    end = 12.0
    edges = np.concatenate([[0.0], rate.jump_times[rate.jump_times < end]])
    edges = np.append(edges, end)
    integral = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.linspace(lo, hi, 801)
        if hi < end:
            x[-1] = np.nextafter(hi, -np.inf)
        values = rbd.availability_rate(x).rate
        integral += np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(x))
    jumps = rate.jumps[rate.jump_times < end].sum()
    change = rbd.point_availability(end) - rbd.point_availability(0.0)
    assert integral + jumps == pytest.approx(change, abs=1e-7)


MEASURES = (
    "birnbaum_importance",
    "improvement_potential",
    "risk_achievement_worth",
    "risk_reduction_worth",
    "criticality_importance",
    "differential_importance",
)


@pytest.mark.parametrize(
    "name",
    [
        "fixed test and repair",
        "fixed test, instant repair",
        "fixed test, exponential repair",
    ],
)
def test_measures_with_tests_that_take_time_tend_to_the_independent(name):
    # #294: while a member's test keeps it off line, it cannot be up, and
    # the system given it up was 0/0. It is the system with it held up
    # then, as for a node outside the groups: so with no shared cause the
    # measures are the independent members' own (to the members' own
    # model's grid, as above), where leaving those times out would move
    # them by the tests' share of the time (0.4% here).
    timing = TIMINGS[name]
    free, tiny = pair(None, timing), pair(0.0, timing)
    grouped = pair(0.1, timing)
    for measure in MEASURES:
        values = getattr(grouped, measure)()
        assert all(np.isfinite(v) or v == np.inf for v in values.values())
        own, near = getattr(free, measure)(), getattr(tiny, measure)()
        for node in "ab":
            assert near[node] == pytest.approx(own[node], rel=3e-5), measure


def test_a_member_in_its_test_is_held_up_and_down():
    # Member b is off line for its test over [170, 172): the pair is down
    # just when a is, so b's Birnbaum measure then (b held up, then held
    # down) is the system's unavailability.
    rbd = pair(0.1, TIMINGS["fixed test, exponential repair"])
    x = np.array([171.0])
    birnbaum = rbd.birnbaum_importance(x=x)["b"]
    assert birnbaum == pytest.approx(rbd.point_unavailability(x), rel=1e-9)


def trapezoid_between_tests(rbd, stop: float, points: int) -> float:
    """The integral from 0 to ``stop`` of the point unavailability by the
    trapezoid rule on ``points`` a piece between the tests on the
    calendar (finely after each, where an outage starts), each piece
    ending just before the next test: the value at a test's time is the
    value just after it."""
    tests = np.unique(
        np.concatenate(
            [
                schedule.offset + schedule.interval * np.arange(0.0, 200.0)
                for schedule in rbd._inspection.values()
            ]
        )
    )
    edges = np.unique(np.concatenate([[0.0, stop], tests]))
    edges = edges[(edges >= 0.0) & (edges <= stop)]
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.unique(
            np.concatenate(
                [
                    np.linspace(lo, min(lo + 60.0, hi), points),
                    np.linspace(lo, hi, points),
                ]
            )
        )
        x[-1] = np.nextafter(hi, -np.inf)
        total += np.trapezoid(rbd.point_unavailability(x), x)
    return total


def test_expected_events_count_the_tests_that_take_time():
    # Each test that takes time takes a working member off line, and the
    # pair down where the other is not up then: a planned outage of the
    # system, counted over a window as the long run counts it (#293),
    # from the group's chain just before and at each test. With no
    # shared cause the counts are the independent members' own; the
    # down time is the window less the mission availability's share;
    # and the simulation counts the same.
    def build(beta):
        timing = TIMINGS["fixed test and repair"]
        a = inspected(2e-3, 100.0, **timing)
        groups = (
            [] if beta is None else [CCFGroup(["a", "b"], BetaFactor(beta))]
        )
        return RepairableRBD(PAIR, {"a": a, "b": dict(a)}, ccf_groups=groups)

    T = 1050.0
    free, tiny = build(None).expected_events(T), build(0.0).expected_events(T)
    assert free.system_planned_outages > 9.0
    assert tiny.system_planned_outages == pytest.approx(
        free.system_planned_outages, rel=3e-5
    )
    # The down times to the members' own model's grid, integrated.
    assert tiny.system_downtime == pytest.approx(
        free.system_downtime, rel=2e-4
    )
    for node in "ab":
        for counted in ("node_inspections", "node_failures"):
            assert getattr(tiny, counted)[node] == pytest.approx(
                getattr(free, counted)[node], rel=3e-5
            ), counted
        assert tiny.node_downtime[node] == pytest.approx(
            free.node_downtime[node], rel=2e-4
        )
    grouped = build(0.2)
    events = grouped.expected_events(T)
    assert events.system_downtime == pytest.approx(
        T * grouped.mission_unavailability(T), rel=1e-9
    )
    # A shared cause fails both members together more often, so a test
    # finds both down more often, with no outage to start.
    assert events.system_planned_outages < free.system_planned_outages
    assert events.system_planned_outages > 0.9 * free.system_planned_outages
    n = 600
    result = grouped.availability(
        T, mc_samples=n, seed=3, control_variate=False, conditional=False
    )
    for exact, counts in (
        (events.system_failures, result.system_failures),
        (events.system_planned_outages, result.system_planned_outages),
    ):
        total = float(np.sum(counts))
        assert total / n == pytest.approx(
            exact, abs=4.0 * max(np.sqrt(total), 1.0) / n
        )
    interval = result.mean_availability_interval()
    assert abs(interval.estimate - (1.0 - events.system_downtime / T)) < (
        4.0 * interval.standard_error
    )


@pytest.mark.parametrize(
    "name", ["exponential test and repair", "fixed test, exponential repair"]
)
def test_the_mission_unavailability_sees_tests_of_an_exponential_length(
    name,
):
    # A test or repair of an exponential length starts a transient at its
    # rate's scale, far shorter than the interval, over which the pair is
    # down until the tests are over: the chain's knots follow it, and the
    # integral over a window refines to that scale (as it does to a
    # unit's closed form, #237). Against the trapezoid rule on a fine
    # grid, and the long run after the first period.
    timing = {"repair": E([1 / 24.0]), "test": E([1 / 8.0])}
    if name == "fixed test, exponential repair":
        timing["test"] = X([8.0])
    rate, interval, T = 2e-6, 8760.0, 3 * 8760.0
    a = inspected(rate, interval, **timing)
    rbd = RepairableRBD(
        PAIR,
        {"a": a, "b": dict(a)},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    )
    mission = rbd.mission_unavailability(T)
    assert mission * T == pytest.approx(
        trapezoid_between_tests(rbd, T, 4001), rel=1e-3
    )
    assert mission == pytest.approx(
        1.0 - rbd.mission_availability(T), rel=1e-6
    )
    # Two of the three periods start with a test and its outage: the
    # long-run's share, the first period's hidden failures a little
    # fewer.
    long_run = rbd.mean_unavailability()
    assert 0.6 * long_run < mission < long_run
    events = rbd.expected_events(T)
    assert events.system_downtime == pytest.approx(mission * T, rel=1e-9)
    assert events.system_planned_outages == pytest.approx(2.0, abs=0.01)
