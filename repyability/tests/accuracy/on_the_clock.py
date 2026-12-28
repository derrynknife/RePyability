"""Units whose lives run on the diagram's clock, under a load or on a duty
plan that changes, and whose repairs take time.

Each right answer follows the stages of the unit's life and of its repair
from one change to the next (``chain.exponential``): under a load that
speeds its life up (accelerated failure time), or on a duty plan, the pace
in force is how fast it goes through its life's stages, and its repair goes
on at its own."""

import functools
import math

import numpy as np
import surpyval as surv

from repyability import RepairableRBD
from repyability.schedule import DutySchedule
from repyability.tests.accuracy.chain import exponential
from repyability.tests.accuracy.repairable import TAKES, a_time, drawn_times
from repyability.tests.accuracy.standard import Answer, drawn, within

HOW = "each stage of the life and the repair followed, change by change"


@functools.cache
def fitted():
    """A gamma life that a load speeds up, for its numbers to be set."""
    rng = np.random.default_rng(1)
    z = rng.uniform(0, 1, 60)
    x = rng.weibull(2.0, 60) * np.exp(-0.4 * z)
    return surv.GammaAFT.fit(x, Z=z[:, None])


def paces(rng, longest):
    """``(starts, paces, period)`` of a pace that changes a few times by
    ``longest``, for good or over and over: between nothing and twice the
    mean's, say."""
    count = int(rng.integers(2, 6))
    period = None
    if rng.random() < 0.5:
        # (A handful of periods, or a few hundred.)
        period = longest / float(np.exp(rng.uniform(0, math.log(300))))
    whole = longest if period is None else period
    starts = np.r_[0.0, np.sort(rng.uniform(0.02, 0.98, count - 1))] * whole
    return starts, np.exp(rng.uniform(-2.5, 1.0, count)), period


def followed(life, mended, starts, pace, period, times):
    """What there has been by each of ``times``: the chance of being down
    then, the failures expected and the time down, of a unit new at 0 whose
    life's stages end at ``pace`` times their rates in turn, and which is as
    new after its repair."""
    stages = [
        (which, at + 1, route)
        for which, time in ((0, life), (1, mended))
        for at, route in enumerate(
            (share, done, k, rate)
            for share, k, rate in time.routes
            for done in range(k)
        )
    ]
    n = len(stages)
    goes, stays = np.zeros((n + 2, n + 2)), np.zeros((n + 2, n + 2))
    begins = {
        which: [
            (i, route[0])
            for i, (whose, _, route) in enumerate(stages)
            if whose == which and route[1] == 0
        ]
        for which in (0, 1)
    }
    for i, (whose, _, (_, done, k, rate)) in enumerate(stages):
        into = stays if whose else goes
        into[i, i] -= rate
        if done + 1 < k:
            into[i, i + 1] += rate
        else:
            for j, share in begins[1 - whose]:
                into[i, j] += rate * share
            if not whose:
                into[i, n] += rate  # a failure
        if whose:
            into[i, n + 1] = 1.0  # time down
    row = np.zeros(n + 2)
    for j, share in begins[0]:
        row[j] = share
    down = np.array([float(whose) for whose, _, _ in stages])

    @functools.cache
    def over(now, length):
        return exponential(pace[now] * goes + stays, length)

    whole = math.inf if period is None else period
    clock, turn, now, found = 0.0, 0, 0, []
    for t in times:
        while clock < t:
            last = now + 1 == len(starts)
            ends = turn * whole if period is not None else 0.0
            ends += whole if last else starts[now + 1]
            until = min(ends, t)
            if until > clock:
                # (A whole stretch, whose length is the same every period.)
                begun = (turn * whole if turn else 0.0) + starts[now]
                length = until - clock
                if until == ends and clock == begun:
                    length = (whole if last else starts[now + 1]) - starts[now]
                row = row @ over(now, length)
            clock = until
            if until == ends:
                now = 0 if last else now + 1
                turn += last
        found.append((row[:n] @ down, row[n], row[n + 1]))
    return np.array(found).T


@drawn(HOW)
def under_a_pace_that_changes(rng):
    """A unit whose load, or duty, changes with the calendar, once or over
    and over, and whose repairs take time: whether it is down, and how often
    it has failed and how long it has been down by then."""
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    loaded = rng.random() < 0.5
    life = a_time(rng, mean, 5, one=loaded)
    mended = a_time(rng, mean * within(rng, TAKES), 3)
    longest = mean * float(10 ** rng.uniform(-0.5, 1.3))
    starts, pace, period = paces(rng, longest)
    if loaded:
        ((_, k, rate),) = life.routes
        given = {
            "reliability": fitted().with_params([float(k), rate, 1.0]),
            "covariates": (
                surv.StepSchedule.from_changepoints(
                    starts, np.log(pace)[:, None]
                )
                if period is None
                else surv.StepSchedule.cyclic(
                    starts, np.log(pace)[:, None], period
                )
            ),
        }
    else:
        # A share of the time, and none of it now and then.
        pace = np.minimum(pace, 1.0)
        pace[rng.random(len(pace)) < 0.3] = 0.0
        if not pace.any():
            pace[0] = 1.0
        if period is None:
            at, shares = starts, pace
        else:
            turns = np.arange(math.ceil(longest / period) + 1)
            at = np.add.outer(turns * period, starts).ravel()
            shares = np.tile(pace, len(turns))
        given = {
            "reliability": life.model(),
            "duty": DutySchedule("hours", tuple(at), tuple(shares)),
        }
    times = np.sort(rng.uniform(0, 1, 3)) * longest
    times = np.r_[drawn_times(rng, longest, 1 / 64)[1:3] / 64, times, longest]
    times = np.unique(times)
    down, failures, time_down = followed(
        life, mended, starts, pace, period, times
    )

    @functools.cache
    def rbd():
        return RepairableRBD(
            [("s", "a"), ("a", "t")],
            {"a": {**given, "repairability": mended.model()}},
        )

    kind = " under a load" if loaded else " on a duty plan"
    said = "RepairableRBD."
    yield Answer(
        said + "point_unavailability" + kind,
        lambda: rbd().point_unavailability(times),
        down,
    )
    yield Answer(
        said + "mission_unavailability" + kind,
        lambda: rbd().mission_unavailability(times),
        time_down / times,
    )
    yield Answer(
        said + "expected_events node_failures" + kind,
        lambda: rbd().expected_events(times).node_failures["a"],
        failures,
    )
