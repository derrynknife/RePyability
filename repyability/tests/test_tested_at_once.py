"""Units tested for hidden failures, of whose tests or repairs a share takes
no time at all (a reset, say, where the others wait for a part): beside every
state that such a unit can be in, followed by hand, and beside sums over what
a first test finds."""

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm, solve

from repyability import RepairableRBD

EVERY = 256.0


def a_tested_unit(life, repair, test=None):
    """A diagram of one unit, tested every ``EVERY``: for ``test``, or for no
    time."""
    inspection = {"interval": EVERY}
    if test is not None:
        inspection["duration"] = test
    spec = {
        "reliability": life,
        "repairability": repair,
        "inspection": inspection,
    }
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


def exponential(mean, at_once=0.0):
    return surv.Exponential.from_params([1 / mean], f0=at_once)


class Followed:
    """A unit of exponential times: working (0), failed and not found yet
    (1), working in a test (2), failed in one (3) or in its repair (4); then
    its failures so far, its tests while it works, and its downtime. Of the
    units put in ``dead`` are dead on arrival, and of the repairs and the tests
    ``mended`` and ``checked`` take no time."""

    def __init__(self, life, repair, test, dead, mended, checked):
        fails, mends, ends = 1 / life, 1 / repair, 1 / test
        flow = np.zeros((8, 8))  # from the column to the row
        new = np.zeros(8)
        new[[0, 1, 5]] = 1 - dead, dead, dead
        for state, rate, to in (
            (0, fails, np.eye(8)[1] + np.eye(8)[5]),
            (2, ends, np.eye(8)[0]),
            (3, ends, mended * new + (1 - mended) * np.eye(8)[4]),
            (4, mends, new),
        ):
            flow[:, state] += rate * to
            flow[state, state] -= rate
        flow[7, 1:5] = 1.0
        self.flow, self.new = flow, new
        test = np.eye(8)
        test[:, 0] = checked * np.eye(8)[0] + (1 - checked) * np.eye(8)[2]
        test[6, 0] = 1.0
        test[:, 1] = checked * (mended * new + (1 - mended) * np.eye(8)[4])
        test[3, 1] = 1 - checked
        self.test = test

    def at(self, t):
        """All of it at a time between two tests."""
        state = self.new.copy()
        for _ in range(int(t // EVERY)):
            state = self.test @ expm(self.flow * EVERY) @ state
        return expm(self.flow * (t % EVERY)) @ state

    def settled(self):
        """What an interval adds to the counts once all is settled."""
        over = self.test @ expm(self.flow * EVERY)
        states = over[:5, :5] - np.eye(5)
        states[0] = 1.0  # one of them holds, as their chances add up to 1
        return over[5:, :5] @ solve(states, np.eye(5)[0])


@pytest.mark.parametrize("dead", [0.0, 0.2])
@pytest.mark.parametrize(
    "repair, test, mended, checked",
    [
        (640.0, 7.0, 0.13, 0.0),
        (640.0, 7.0, 0.13, 0.2),
        (40.0, 7.0, 0.5, 0.2),
        (40.0, 9.0, 0.0, 0.5),
    ],
)
def test_a_unit_of_exponential_times(repair, test, mended, checked, dead):
    unit = Followed(2000.0, repair, test, dead, mended, checked)
    rbd = a_tested_unit(
        exponential(2000.0, dead),
        exponential(repair, mended),
        exponential(test, checked),
    )
    t = EVERY * np.array([0.5, 1, 1, 1, 1.5, 2, 5, 5, 40])
    t = t + [0, 0.01, 1, 44, 0, 0.1, 1, 100, 60]
    right = np.array([unit.at(each) for each in t]).T
    np.testing.assert_allclose(
        rbd.point_unavailability(t), right[1:5].sum(axis=0), rtol=1e-6
    )
    events = rbd.expected_events(t)
    np.testing.assert_allclose(events.system_failures, right[5], rtol=1e-6)
    np.testing.assert_allclose(
        events.system_planned_outages, right[6], rtol=1e-6
    )
    np.testing.assert_allclose(events.system_downtime, right[7], rtol=1e-6)
    # In the long run too, in which a test in no time also ends a spell of
    # working, as over a window (it did not: with half of them in no time, a
    # mean up time 79% too long).
    failures, tests, down = unit.settled()
    np.testing.assert_allclose(
        [
            rbd.mean_unavailability(),
            rbd.system_failure_frequency(),
            rbd.mean_up_time(),
            rbd.mean_down_time(),
        ],
        [
            down / EVERY,
            failures / EVERY,
            (EVERY - down) / (failures + tests),
            down / (failures + tests),
        ],
        rtol=1e-6,
    )


def lived(shape, t):
    return -np.expm1(-((t / 2000.0) ** shape))


def after_repairs(shape, mean, s, rate=False):
    """The chance that a unit put in as a repair of this ``mean`` is over has
    failed ``s`` after that repair began, or the ``rate`` of it: summed over
    the age it fails at."""
    ends = s * 2.0 ** -np.arange(200.0, -1.0, -1.0)
    long = s - mean * np.array([0.1, 0.3, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    ends = np.unique(np.r_[ends, long[long > 0], s * np.linspace(0.05, 1, 20)])
    x, w = np.polynomial.legendre.leggauss(40)
    half = np.diff(ends) / 2
    ages = (ends[:-1] + half)[:, None] + half[:, None] * x
    density = shape / 2000.0 * (ages / 2000.0) ** (shape - 1)
    density = density * (1 - lived(shape, ages))

    def back(since):
        if rate:
            return np.exp(-since / mean) / mean
        return -np.expm1(-since / mean)

    first = lived(shape, ends[0]) * back(s)
    return first + (half * ((back(s - ages) * density) @ w)).sum()


@pytest.mark.parametrize("dead", [0.0, 0.2])
@pytest.mark.parametrize("shape", [0.5, 2.5])
@pytest.mark.parametrize("length", [0.0, 7.0])
@pytest.mark.parametrize("at_once, mean", [(0.5, 40.0), (0.13, 640.0)])
def test_a_unit_that_wears_or_not_after_its_first_test(
    at_once, mean, length, shape, dead
):
    # What the test finds failed is back as it ends, or a repair later. The
    # chance of being down just after was up to 2.5 times what is right, and
    # the failures by the very end of the test up to 10% too many: the units
    # back at that instant were followed as if they came over a stretch of
    # time.
    live = 1 - dead
    life = surv.Weibull.from_params([2000.0, shape], f0=dead)
    test = surv.ExactEventTime.from_params([length]) if length else None
    rbd = a_tested_unit(life, exponential(mean, at_once), test)
    s = np.array([1e-2, 0.03, 1.0, 10.0, 100.0])
    found = live * lived(shape, EVERY) + dead
    works = live * (1 - lived(shape, EVERY))
    going = (1 - at_once) * np.exp(-s / mean)  # still in its repair

    def again(rate):
        late = [after_repairs(shape, mean, each, rate) for each in s]
        return found * live * (1 - at_once) * np.array(late)

    fails = live * (lived(shape, EVERY + s) - lived(shape, EVERY))
    fails = fails + found * live * at_once * lived(shape, s) + again(False)
    fails = fails + found * dead * (1 - going)
    t = EVERY + length + s
    np.testing.assert_allclose(
        rbd.point_unavailability(t), found * going + fails, rtol=1e-5
    )
    np.testing.assert_allclose(
        rbd.expected_events(t).system_failures, found + fails, rtol=1e-6
    )
    hazards = [
        shape / 2000.0 * (age / 2000.0) ** (shape - 1)
        for age in (EVERY + s, s)
    ]
    rate = live * (1 - lived(shape, EVERY + s)) * hazards[0]
    rate = rate + found * live * at_once * (1 - lived(shape, s)) * hazards[1]
    rate = rate + again(True) + found * dead * going / mean
    np.testing.assert_allclose(rbd.failure_frequency(t), rate, rtol=1e-4)
    # At that very instant those dead on arrival are in, and down, but their
    # failures fall outside a window that ends on it.
    ends = [EVERY + length]
    np.testing.assert_allclose(
        rbd.expected_events(ends).system_failures, [found], rtol=1e-12
    )
    np.testing.assert_allclose(
        rbd.point_availability(ends),
        [works + found * at_once * live],
        rtol=1e-12,
    )
