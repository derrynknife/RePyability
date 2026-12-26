"""Common-cause groups tested for hidden failures, of whose members' tests or
repairs a share takes no time at all (a reset, say, where the others wait for
a part): beside every state that a pair can be in, followed by hand, and
beside the same units with no common cause."""

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm, solve

from repyability import BetaFactor, CCFGroup, NodeState, RepairableRBD

EVERY, LIFE = 200.0, 1500.0
UNITS = ["a", "b"]


def exponential(mean, at_once=0.0):
    return surv.Exponential.from_params([1 / mean], f0=at_once)


def a_pair(repair, test=None, shared=None, coverage=1.0):
    """Two units in parallel, tested together every ``EVERY``: for ``test``,
    or for no time. A cause they share is a ``shared`` part of their failure
    rate."""
    inspection = {"interval": EVERY}
    if test is not None:
        inspection["duration"] = test
    if coverage < 1:
        inspection |= {"coverage": coverage, "full_test": 3 * EVERY}
    spec = {
        "reliability": exponential(LIFE),
        "repairability": repair,
        "inspection": inspection,
    }
    groups = shared and [CCFGroup(UNITS, BetaFactor(shared))]
    edges = [end for unit in UNITS for end in (("s", unit), (unit, "t"))]
    return RepairableRBD(edges, dict.fromkeys(UNITS, spec), ccf_groups=groups)


class Followed:
    """Two units, each working (0), failed and not found yet (1), working in
    a test (2), failed in one (3) or in its repair (4); then the system's
    failures so far, its planned outages and its downtime. Of the repairs and
    the tests ``mended`` and ``checked`` take no time; with no ``test`` none of
    the tests is an outage."""

    def __init__(self, repair, mended, test, checked, shared):
        go = np.eye(5)  # a state's row
        found = mended * go[0] + (1 - mended) * go[4]
        own = np.zeros((5, 5))  # from the column to the row
        for state, rate, to in (
            (0, (1 - shared) / LIFE, go[1]),
            (2, 1 / (test or 1), go[0]),
            (3, 1 / (test or 1), found),
            (4, 1 / repair, go[0]),
        ):
            own[:, state] = rate * (to - go[state])
        struck, tested = np.eye(5), np.eye(5)
        struck[:, 0] = go[1]
        tested[:, 0] = checked * go[0] + (1 - checked) * go[2]
        tested[:, 1] = checked * found + (1 - checked) * go[3]
        first, second = (np.indices((5, 5)) == 0).reshape(2, -1)
        self.flow, self.test = np.zeros((28, 28)), np.eye(28)
        self.flow[:25, :25] = (
            np.kron(own, np.eye(5))
            + np.kron(np.eye(5), own)
            + shared / LIFE * (np.kron(struck, struck) - np.eye(25))
        )
        self.flow[25, :25] = (
            shared * (first | second) + (1 - shared) * (first ^ second)
        ) / LIFE
        self.flow[27, :25] = ~(first | second)
        self.test[:25, :25] = np.kron(tested, tested)
        # Both are off line at once, for however short a time.
        self.test[26, :25] = (first | second) * (test is not None)
        self.down = self.flow[27, :25]

    def at(self, t):
        """All of it at a time that is no test's."""
        state = np.eye(28)[0]
        for _ in range(int(t // EVERY)):
            state = self.test @ expm(self.flow * EVERY) @ state
        return expm(self.flow * (t % EVERY)) @ state

    def settled(self):
        """What an interval adds to the counts once all is settled."""
        over = self.test @ expm(self.flow * EVERY)
        states = over[:25, :25] - np.eye(25)
        states[0] = 1.0  # one of them holds, as their chances add up to 1
        return over[25:, :25] @ solve(states, np.eye(25)[0])


@pytest.mark.parametrize("shared", [0.02, 0.3])
@pytest.mark.parametrize(
    "repair, mended, test, checked",
    [
        (4.0, 0.5, None, 1.0),
        (90.0, 0.1, None, 1.0),
        (4.0, 0.0, 1.0, 0.3),
        (4.0, 0.5, 5.0, 0.3),
        (90.0, 0.5, 5.0, 0.6),
    ],
)
def test_a_pair_of_exponential_times(repair, mended, test, checked, shared):
    # Each test and repair was taken to last some time: just after a test the
    # pair was down up to four times as often as it is.
    pair = Followed(repair, mended, test, checked, shared)
    rbd = a_pair(
        exponential(repair, mended),
        test and exponential(test, checked),
        shared,
    )
    t = EVERY * np.array([0.5, 1, 1, 1, 1.5, 2, 5, 5, 40])
    t = t + [0, 1e-3, 1, 44, 0, 0.1, 1, 100, 60]
    right = np.array([pair.at(each) for each in t]).T
    np.testing.assert_allclose(
        rbd.point_unavailability(t), pair.down @ right[:25], rtol=1e-6
    )
    events = rbd.expected_events(t)
    np.testing.assert_allclose(
        [
            events.system_failures,
            events.system_planned_outages,
            events.system_downtime,
        ],
        right[25:],
        rtol=1e-6,
    )
    failures, outages, down = pair.settled()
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
            (EVERY - down) / (failures + outages),
            down / (failures + outages),
        ],
        rtol=1e-6,
    )


GAMMA = surv.Gamma.from_params([2.0, 0.5], f0=0.4)
EXACT = surv.ExactEventTime.from_params


@pytest.mark.parametrize(
    "repair, test, coverage",
    [
        (GAMMA, surv.Gamma.from_params([2.0, 2.0], f0=0.2), 1.0),
        (GAMMA, EXACT([3.0]), 1.0),
        (EXACT([6.0]), exponential(1.0, 0.3), 1.0),
        (exponential(4.0, 0.5), exponential(1.0, 0.3), 0.7),
    ],
    ids=["both vary", "fixed test", "fixed repair", "tests that miss"],
)
def test_next_to_nothing_shared_is_as_good_as_nothing(repair, test, coverage):
    # The units alone are worked out another way, each by itself.
    apart, tied = (
        a_pair(repair, test, shared, coverage) for shared in (None, 1e-9)
    )
    t = EVERY + np.array([0.0, 1e-3, 0.5, 2.0, 5.0, 20.0, 150.0, 200.0, 802.0])
    # (Where tests can miss a failure, a start from new alone is taken.)
    down_at_first = {"a": NodeState(alive=False, down_for=1.5)}
    for state in (None, down_at_first)[: 1 if coverage < 1 else 2]:
        down, down_too = (
            rbd.point_unavailability(t, state=state) for rbd in (apart, tied)
        )
        np.testing.assert_allclose(down_too, down, rtol=2e-4)
        events, events_too = (
            rbd.expected_events(t, state=state) for rbd in (apart, tied)
        )
        for name in ("failures", "planned_outages", "downtime"):
            np.testing.assert_allclose(
                getattr(events_too, f"system_{name}"),
                getattr(events, f"system_{name}"),
                rtol=2e-4,
            )
    for name in ("mean_unavailability", "mean_up_time", "mean_down_time"):
        np.testing.assert_allclose(
            getattr(tied, name)(), getattr(apart, name)(), rtol=2e-4
        )
