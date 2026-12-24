"""Units with hidden failures, some of which are dead on arrival or never
fail, or whose life is of two modes: the spares they use, and their values over
time and in the long run, against every state such a unit can be in at its
tests, followed by hand."""

import numpy as np
import pytest
import surpyval as surv
from surpyval import MixtureModel

from repyability import NodeState, RepairableRBD
from repyability.rbd import _long_run

T = 100.0
RATES = (1 / 400.0, 1 / 90.0)


def used(tests, modes, dead=0.0, never=0.0, repair=0.0, find=1.0, full=1):
    """The chance of each number of failures found at the first ``tests``
    tests of a new unit, tested every ``T`` in no time and replaced
    ``repair`` intervals after the test that finds it failed; ``modes`` are
    the weights and the failure rates of the units that fail in the end. A
    test finds a failure with the chance ``find``, or if it is one in
    ``full``, for certain; one that it misses waits for the next of those.

    A unit is failed since the last test, missed by one, working (by its
    mode), one that never fails, or to come some tests on."""
    whole, part = int(repair), round(repair % 1.0, 9)
    kinds = len(modes) + 3
    waiting = whole + 1
    # chance[n, state], the last ``waiting`` states units to come.
    chance = np.zeros((tests + 1, kinds + waiting))

    def put_in(row, share, left):
        """New units, ``left`` of an interval before the next test."""
        row[0] += share * dead
        row[2] += share * never
        for k, (weight, rate) in enumerate(modes):
            lasts = np.exp(-rate * left * T)
            mine = share * (1 - dead - never) * weight
            row[0] += mine * (1 - lasts)
            row[3 + k] += mine * lasts

    put_in(chance[0], 1.0, 1.0)
    for n in range(1, tests + 1):
        sure = find == 1.0 or n % full == 0
        after = np.zeros_like(chance)
        for count, row in enumerate(chance):
            found = row[0] * (1.0 if sure else find) + sure * row[1]
            after[count, 1] += (not sure) * (row[1] + (1 - find) * row[0])
            after[count, 2] += row[2]
            for k, (_, rate) in enumerate(modes):
                lasts = np.exp(-rate * T)
                after[count, 0] += row[3 + k] * (1 - lasts)
                after[count, 3 + k] += row[3 + k] * lasts
            # Those to come: one interval nearer, or in within this one.
            coming = row[kinds:]
            put_in(after[count], coming[0], 1.0 - part)
            after[count, kinds:-1] += coming[1:]
            if found and count < tests:
                if whole:
                    after[count + 1, kinds + whole - 1] += found
                else:
                    put_in(after[count + 1], found, 1.0 - part)
        chance = after
    return chance.sum(axis=1)


def a_unit(life, repair, find, full):
    inspection = {"interval": T}
    if find < 1.0:
        inspection |= {"coverage": find, "full_test": full * T}
    spec = {
        "reliability": life,
        "repairability": (
            surv.ExactEventTime.from_params([repair * T])
            if repair
            else "instant"
        ),
        "inspection": inspection,
    }
    return RepairableRBD([("in", "a"), ("a", "out")], {"a": spec})


@pytest.mark.parametrize("repair", [0.0, 0.4, 1.7, 2.0])
@pytest.mark.parametrize("find, full", [(1.0, 1), (0.6, 3)])
@pytest.mark.parametrize("dead, never", [(0.3, 0), (0, 0.4), (0.2, 0.25)])
def test_shares_dead_on_arrival_or_that_never_fail(
    dead, never, find, full, repair
):
    # (A share dead on arrival is found by the test after it is put in.)
    life = surv.Exponential.from_params([RATES[1]], f0=dead, lfp_p=1 - never)
    demand = a_unit(life, repair, find, full).spares_demand(11.5 * T)["a"]
    right = used(11, [(1.0, RATES[1])], dead, never, repair, find, full)
    given = np.pad(demand.probabilities, (0, 12))[:12]
    assert given == pytest.approx(right, abs=1e-9)
    assert demand.mean == pytest.approx(np.arange(12) @ right, rel=1e-8)


@pytest.mark.parametrize("dead, never", [(0.3, 0), (0, 0.4)])
def test_shares_of_a_life_with_a_grid(dead, never):
    # The same exponential life, followed as any other life is.
    life = surv.Weibull.from_params(
        [1 / RATES[1], 1.0 + 1e-7], f0=dead, lfp_p=1 - never
    )
    demand = a_unit(life, 1.7, 0.6, 3).spares_demand(11.5 * T)["a"]
    right = used(11, [(1.0, RATES[1])], dead, never, 1.7, 0.6, 3)
    given = np.pad(demand.probabilities, (0, 12))[:12]
    assert given == pytest.approx(right, abs=1e-5)


@pytest.mark.parametrize("repair", [0.0, 0.4, 1.7])
def test_a_life_of_two_modes(repair):
    life = MixtureModel.from_params(
        surv.Exponential, [[rate] for rate in RATES], [0.7, 0.3]
    )
    modes = [(0.7, RATES[0]), (0.3, RATES[1])]
    demand = a_unit(life, repair, 0.6, 3).spares_demand(11.5 * T)["a"]
    right = used(11, modes, repair=repair, find=0.6, full=3)
    given = np.pad(demand.probabilities, (0, 12))[:12]
    assert given == pytest.approx(right, abs=1e-5)


def followed(times, dead, never, repair, find, full):
    """By each of the increasing ``times``, of the same unit of one mode:
    its chance of being up, and its failures and those found before it,
    interval by interval. New units go in ``part`` of an interval after a
    test (at once with a repair in no time)."""
    whole, part = int(repair), round(repair % 1.0, 9)
    rate, fails = RATES[1], 1 - dead - never
    failed, missed, works, lasting = dead, 0.0, fails, never
    failures, found = dead, 0.0
    coming = np.zeros(whole + 1)
    out, times, n = [], list(times), 0
    while times:
        put_in, late = coming[0], 1.0 - part
        while times and times[0] <= (n + 1) * T - 1e-9:
            s = times.pop(0) - n * T
            up = works * np.exp(-rate * s) + lasting
            so_far = failures - works * np.expm1(-rate * s)
            age = s - part * T
            if age >= 0:
                up += put_in * (never + fails * np.exp(-rate * age))
            if age > 0:  # one put in dead at a time fails then, not before
                so_far += put_in * (dead - fails * np.expm1(-rate * age))
            out.append((up, so_far, found))
        lasts = np.exp(-rate * T)
        left = put_in * fails * np.exp(-rate * late * T)
        new = works * (1 - lasts) + put_in * (1 - never) - left
        failures, failed = failures + new, failed + new
        works, lasting = works * lasts + left, lasting + put_in * never
        n += 1
        sure = find == 1.0 or n % full == 0
        now = failed * (1.0 if sure else find) + sure * missed
        missed = 0.0 if sure else missed + failed * (1 - find)
        failed, found = 0.0, found + now
        coming = np.append(coming[1:], 0.0)
        coming[whole] += now
    return np.array(out).T


SHARES = [(0.3, 0), (0, 0.4), (0.2, 0.25)]


@pytest.mark.parametrize("repair", [0.0, 0.4, 1.7, 2.0])
@pytest.mark.parametrize("find, full", [(1.0, 1), (0.6, 3)])
@pytest.mark.parametrize("dead, never", SHARES)
def test_the_shares_over_time(dead, never, find, full, repair):
    life = surv.Exponential.from_params([RATES[1]], f0=dead, lfp_p=1 - never)
    rbd = a_unit(life, repair, find, full)
    # (Two of the times are those at which units are put in.)
    times = [1.0, 99.0, 139.0, 140.0, 141.0, 270.0, 333.0, 555.0, 1234.5]
    up, failures, found = followed(times, dead, never, repair, find, full)
    assert rbd.point_availability(times) == pytest.approx(up, abs=1e-12)
    for k, time in enumerate(times):
        events = rbd.expected_events(time)
        right = pytest.approx(failures[k], abs=1e-12)
        assert events.node_failures["a"] == right
        assert events.system_failures == right
        assert events.node_corrective["a"] == pytest.approx(
            found[k], abs=1e-12
        )


@pytest.mark.parametrize("repair", [0.0, 0.4, 2.0])
@pytest.mark.parametrize("find, full", [(1.0, 1), (0.6, 3)])
def test_the_shares_in_the_long_run(find, full, repair):
    life = surv.Exponential.from_params([RATES[1]], f0=0.3)
    rbd = a_unit(life, repair, find, full)
    # What a period of the full tests has, once settled.
    points, weights = np.polynomial.legendre.leggauss(12)
    cells = np.linspace(0.0, full * T, 10 * full + 1)[:-1]
    at = 300 * T + (cells[:, None] + 5.0 * (points + 1.0)).ravel()
    up, *_ = followed(at, 0.3, 0, repair, find, full)
    down = 1.0 - up.reshape(-1, 12) @ weights / 2.0
    assert rbd.mean_unavailability() == pytest.approx(down.mean(), rel=1e-10)
    ends = [300 * T + 1.0, (300 + full) * T + 1.0]
    _, failures, _ = followed(ends, 0.3, 0, repair, find, full)
    assert rbd.system_failure_frequency() == pytest.approx(
        np.diff(failures)[0] / (full * T), rel=1e-10
    )


def test_a_unit_that_may_never_fail_ends_as_one_that_does_not():
    life = surv.Exponential.from_params([RATES[1]], f0=0.2, lfp_p=0.75)
    rbd = a_unit(life, 0.4, 0.6, 3)
    assert rbd.mean_unavailability() == 0.0
    assert rbd.system_failure_frequency() == 0.0


def three(life, repair, test, find):
    """Two tested units back in service together, beside one that is not."""
    inspection = {"interval": T, "duration": test}
    if find < 1.0:
        inspection |= {"coverage": find, "full_test": 3 * T}
    tested = {"repairability": repair, "inspection": inspection}
    other = {
        "reliability": surv.Weibull.from_params([200.0, 1.3]),
        "repairability": surv.LogNormal.from_params([2.5, 0.6]),
    }
    edges = [(a, b) for x in "abc" for a, b in (("in", x), (x, "out"))]
    parts = {name: {"reliability": life, **tested} for name in "ac"}
    return RepairableRBD(edges, {**parts, "b": other})


@pytest.mark.parametrize("dead", [0.0, 0.25])
@pytest.mark.parametrize(
    "back, find", [(95.0, 1.0), (130.0, 0.6), (None, 1.0)]
)
def test_units_back_at_one_time_in_the_long_run(back, find, dead):
    """The long run's events against a late window's: units put in at one
    exact time, and with a test and a repair as long as the interval, just as
    the next test falls; and by repairs that vary."""
    exact = surv.ExactEventTime.from_params
    repair = surv.LogNormal.from_params([3.5, 0.8])
    if back is not None:
        repair = exact([back])
    shares = {"f0": dead} if dead else {}
    life = surv.Weibull.from_params([150.0, 1.7], **shares)
    rbd = three(life, repair, exact([5.0]), find)
    settled = 21 if back is None else 60
    late, later = (rbd.expected_events(n * T) for n in (settled, settled + 3))
    failures = later.system_failures - late.system_failures
    assert rbd.system_failure_frequency() * 3 * T == pytest.approx(
        failures, rel=1e-6
    )
    planned = later.system_planned_outages - late.system_planned_outages
    rates = _long_run._exact_terms(rbd, (), ())[1]
    assert rates * 3 * T == pytest.approx(planned, rel=1e-6)


@pytest.mark.parametrize("since", [30.0, 40.0])
@pytest.mark.parametrize("repair", [0.4, 1.4, 1.7])
def test_the_shares_from_the_long_run(repair, since):
    life = surv.Exponential.from_params([RATES[1]], f0=0.3)
    rbd = a_unit(life, repair, 1.0, 1)
    state = {"a": NodeState(stationary=True, since_scheduled=since)}
    # The times at which units are put in too: at 0, one has been.
    times = [5.0, 10.0, 11.0, 40.0, 41.0, 110.0, 520.0]
    late = 300 * T + since
    at = [late + 1e-7, *(late + time for time in times)]
    up, failures, _ = followed(at, 0.3, 0, repair, 1.0, 1)
    given = rbd.point_availability(times, state=state)
    assert given == pytest.approx(up[1:], abs=1e-10)
    for time, right in zip(times, failures[1:] - failures[0]):
        events = rbd.expected_events(time, state=state)
        assert events.system_failures == pytest.approx(right, abs=1e-9)


@pytest.mark.parametrize(
    "state",
    [None, NodeState(age=0.0, since_scheduled=60.0)]
    + [NodeState(age=80.0, since_scheduled=60.0)]
    + [NodeState(alive=False, down_for=20.0, since_scheduled=60.0)],
)
def test_tests_and_repairs_that_vary_against_the_simulation(state):
    life = surv.Weibull.from_params([150.0, 1.7], f0=0.2, lfp_p=0.7)
    repair = surv.LogNormal.from_params([3.5, 0.8])
    rbd = three(life, repair, surv.LogNormal.from_params([1.5, 0.4]), 1.0)
    state = None if state is None else {"a": state}
    events = rbd.expected_events(530.0, state=state)
    runs = 20_000
    seen = rbd.availability(
        530.0, mc_samples=runs, seed=4, state=state, control_variate=False
    )
    for right, count in (
        (events.system_failures, seen.system_failures),
        (events.system_planned_outages, seen.system_planned_outages),
    ):
        # (Not far from Poisson counts: four standard errors.)
        assert abs(count / runs - right) < 4 * np.sqrt(right / runs)
    assert events.system_downtime / 530.0 == pytest.approx(
        1 - seen.mean_availability, abs=4 * seen.availability_se.max()
    )


def test_what_the_shares_are_refused_with():
    life = surv.Weibull.from_params([150.0, 1.7], f0=0.2, hr=2.0)
    with pytest.raises(NotImplementedError, match="has a hazard ratio"):
        a_unit(life, 0.4, 0.6, 3).point_availability(100.0)


def test_a_share_that_never_fails_has_no_stock():
    life = surv.Exponential.from_params([RATES[1]], lfp_p=0.6)
    rbd = a_unit(life, 0.4, 1.0, 1)
    with pytest.raises(NotImplementedError, match="no long run"):
        rbd.spares_stock(500.0, fill_rate=0.9)


def test_the_stock_for_units_some_dead_on_arrival():
    # Tested and replaced in no time, one interval in every so many on
    # average replaces it, and a lead time of an interval has one test.
    life = surv.Exponential.from_params([RATES[1]], f0=0.3)
    stock = a_unit(life, 0.0, 1.0, 1).spares_stock(T, fill_rate=0.9)["a"]
    lasts = np.exp(-RATES[1] * T)
    every = 1 + 0.7 * lasts / (1 - lasts)
    assert stock.on_order == pytest.approx([1 - 1 / every, 1 / every])
