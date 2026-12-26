"""A repaired unit of another life from a time on: replaced then, or kept in
service until it next comes out, whatever its maintenance.

Tested, it is followed from state to state (``chain.Chain``) by the guide's
words. Replaced at an age, its state is ``by_age``'s, up to the upgrade with
the old life and from there with the new; or, where the units put in before
the upgrade keep the old life past it, it is played one event at a time."""

import functools
import math
from dataclasses import replace

import numpy as np
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.tests.accuracy import repairable
from repyability.tests.accuracy.by_age import (
    COUNTS,
    ByAge,
    as_a_slope,
    coming_and_going,
    equations,
    moved,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.parts import Timed
from repyability.tests.accuracy.shared import a_mean, estimated, steady
from repyability.tests.accuracy.standard import Answer, drawn, often
from repyability.tests.accuracy.systems import Stages, Unit, is_planned

HOW = repairable.HOW
ONE: list = [("s", "a"), ("a", "t")]
SAID = "RepairableRBD."
RUNS = 600


class Upgraded:
    """A tested unit of another life from an upgrade on: the unit in service
    then is replaced in no time (one off line for its test, once that is
    over), or ``kept`` until a test finds it failed. ``units`` are what it is
    before and after, of one plan.

    A state is ``(upgraded, whose life the unit has, whether it is replaced
    once its test is over, the unit's own)``."""

    def __init__(self, units, kept):
        self.units, self.kept = units, kept

    @staticmethod
    def goes_on(own) -> bool:
        """Whether a unit is still in service, in a state of its own."""
        return own[0] == "up" or own[0] == "test" and own[2] != "failed"

    def put_in(self, chance, counts):
        for c, own, more in self.units[1].new():
            yield chance * c, (1, 1, False, own), {**counts, **more}

    def after(self, state, outcomes):
        """What the unit's own ``outcomes`` make of a state."""
        upgraded, which, swap, own = state
        for chance, then, counts in outcomes:
            if swap and then == own[2]:
                more = {"preventive": 1.0} if then[0] == "up" else {}
                yield from self.put_in(chance, {**counts, **more})
                continue
            if own[0] == "up" and is_planned(then):
                counts = {**counts, "planned outages": 1.0}
            same = self.goes_on(own) and self.goes_on(then)
            life = which if same else upgraded
            swaps = swap and then[0] == "test"
            yield chance, (upgraded, life, swaps, then), counts

    def unit(self, state):
        """The unit whose rules a state follows."""
        return self.units[state[1] if self.goes_on(state[3]) else state[0]]

    def upgrade(self, state):
        own = state[3]
        # (Replaced at once too: one in a test that misses its failure.)
        unseen = (
            own[0] == "hidden" or own[0] == "test" and own[2][0] == "hidden"
        )
        if not self.kept and (own[0] == "up" or unseen):
            up = own[0] == "up"
            return self.put_in(1.0, {"preventive": 1.0} if up else {})
        going = self.goes_on(own)
        swap = going and not self.kept
        return [(1.0, (1, state[1] if going else 1, swap, own), {})]

    def chain(self, dates, start=None) -> Chain:
        """Its states, from new or from the chances of each at the
        ``start``."""

        def due(t):
            return lambda state: self.after(
                state, self.unit(state).due(t)(state[3])
            )

        new = () if start else self.units[0].new()
        start = dict(start or {})
        begun: dict = {}
        for chance, own, counts in new:
            start[0, 0, False, own] = chance
            for count, n in counts.items():
                begun[count] = begun.get(count, 0.0) + chance * n
        return Chain(
            start,
            lambda s: self.after(s, self.unit(s).moves(s[3])),
            lambda s: {
                "downtime": float(s[3][0] != "up"),
                "planned downtime": float(is_planned(s[3])),
            },
            {"upgrade": self.upgrade, **{t: due(t) for t in dates}},
            begun,
        )


def first_of(due):
    return due[0]


def a_tested_plan(rng, every, kind):
    """How a unit is tested and how long its repairs take: the class of unit
    and what it is given. All in no time (``kind`` ``"none"``), or of
    ``"fixed"`` or ``"varying"`` lengths; and some of the tests missing
    failures."""
    found, full = 1.0, 1
    if rng.random() < 0.5:
        found, full = float(rng.uniform(0.3, 0.99)), int(rng.integers(2, 4))
    first = every if rng.random() < 0.5 else int(rng.integers(1, every))
    if kind == "none":
        return Unit, {"tested": (every, first, None, found, full)}
    if kind == "fixed":
        lasts, mend = (int(rng.integers(0, every // 4)) for _ in "ab")
        plan = (every, first, lasts, found, full)
        return Timed, {"tested": plan, "mend": mend}
    lasts, mend = (steady(40 / every / rng.uniform(0.05, 1)) for _ in "ab")
    return Unit, {"tested": (every, first, lasts, found, full), "repair": mend}


def compared(rng, rbd, t, down, counts, state=None):
    """What a unit does by the times ``t``, worked out and simulated,
    beside its chance of being ``down`` and its ``counts``."""
    one = len(t) // 2
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t, state=state),
        down,
    )
    yield Answer(
        SAID + "point_availability",
        lambda: rbd.point_availability(t[one], state=state),
        1 - np.asarray(down)[one],
    )
    events = functools.cache(lambda: rbd.expected_events(t, state=state))
    yield Answer(
        SAID + "expected_events system_planned_downtime",
        lambda: events().system_planned_downtime,
        counts.pop("planned downtime"),
        size=counts["downtime"],
    )
    yield Answer(
        SAID + "expected_events system_planned_outages",
        lambda: events().system_planned_outages,
        counts.pop("planned outages"),
    )
    for count, right in counts.items():
        yield Answer(
            f"{SAID}expected_events node_{count}",
            lambda count=count: getattr(events(), "node_" + count)["a"],
            right,
        )
    # (As many as see a thousand failures, where fewer do.)
    fails = counts["failures"][-1]
    runs = min(RUNS, max(100, math.ceil(1000 / fails))) if fails else RUNS
    if often(runs * fails):
        given = {
            "mc_samples": runs,
            "seed": int(rng.integers(2**31)),
            "state": state,
        }
        run = rbd.availability(t[-1], control_variate=False, **given)
        yield estimated(
            SAID + "availability mean_availability",
            run.mean_availability_interval(),
            1 - counts["downtime"][-1] / t[-1],
        )
        # Each simulation's failures say how far their mean may be off.
        seen = rbd.simulate_timelines(t[-1], **given).system.failures
        yield Answer(
            SAID + "availability system_failures",
            run.system_failures / runs,
            fails,
            standard_error=seen.std(ddof=1) / math.sqrt(runs),
        )


@drawn(HOW)
def tested_at_once_across_an_upgrade(rng):
    """A tested unit upgraded at a time to another life, the unit in service
    then replaced, and kept, its tests and repairs in no time."""
    for kept in (False, True):
        yield from upgraded_and_tested(rng, "none", kept)


@drawn(HOW)
def tested_for_fixed_times_across_an_upgrade(rng):
    """The same, its tests and repairs of fixed lengths."""
    for kept in (False, True):
        yield from upgraded_and_tested(rng, "fixed", kept)


@drawn(HOW)
def tested_for_varying_times_across_an_upgrade(rng):
    """The same, its tests and repairs of lengths that vary."""
    for kept in (False, True):
        yield from upgraded_and_tested(rng, "varying", kept)


def upgraded_and_tested(rng, how, kept):
    mean = a_mean(rng)
    every = max(12, int(mean * 10 ** rng.uniform(-1, 0.2)))
    kind, plan = a_tested_plan(rng, every, how)
    # (Shares dead on arrival or never failing are taken by the first alone.)
    a_life = repairable.a_life if how == "none" else repairable.a_time
    units = tuple(
        kind(a_life(rng, m, 3, one=True), **plan)
        for m in (mean, mean * float(rng.uniform(1.2, 4)))
    )
    at = int(every * rng.uniform(0.3, 4)) + 1
    if how != "none" and rng.random() < 0.6:
        # In the midst of a test, or of the repair after it.
        _, first, lasts, *_ = plan["tested"]
        lasts = lasts if how == "fixed" else lasts.mean
        at = first + every * int(rng.integers(0, 3))
        at += int(rng.uniform(0.2, 1.2) * lasts) + 1
    while units[0].due(at):
        at += 1
    unit = Upgraded(units, kept)
    until = at + 3 * every
    dates = [t for t in range(1, until + 1) if units[0].due(t)]
    schedule = sorted(
        [*((t, t) for t in dates), (at, "upgrade")], key=lambda x: x[0]
    )
    steps = np.r_[
        rng.integers(1, at + 1, 2), rng.integers(at, until, 5), until
    ]
    steps = np.setdiff1d(steps, [*dates, at])
    if not steps.size or steps[-1] < at:
        steps = np.r_[steps, dates[-1] + 1]
    chain = unit.chain(dates)
    found, n = chain.follow(steps, 1.0, schedule), len(chain.states)
    spec = units[0].spec(1.0)
    spec["upgrade"] = {
        "at": float(at),
        "reliability": units[1].life.model(),
        "replace_in_service": not unit.kept,
    }
    rbd, t = RepairableRBD(ONE, {"a": spec}), steps.astype(float)
    yield Answer(
        SAID + "failure_frequency",
        lambda: rbd.failure_frequency(t),
        found.rows[:, :n] @ chain.rates[:n, n + chain.names["failures"]],
    )
    # How fast it comes back, less how fast it goes down.
    up = np.array([state[3][0] == "up" for state in chain.states])
    moves = chain.rates[:n, :n] * (up[:, None] != up)
    flows = found.rows[:, :n] @ np.column_stack(
        [moves[:, up].sum(axis=1), moves[:, ~up].sum(axis=1)]
    )
    yield Answer(
        SAID + "availability_rate rate",
        lambda: rbd.availability_rate(t).rate,
        flows[:, 0] - flows[:, 1],
        size=flows.sum(axis=1),
    )
    names = ("failures", "preventive", "inspections", "downtime")
    names += ("planned downtime", "planned outages")
    yield from compared(
        rng,
        RepairableRBD(ONE, {"a": spec}),
        steps.astype(float),
        found.probability(lambda s: s[3][0] != "up"),
        {name: found.count(name) for name in names},
    )


@drawn(HOW)
def spares_a_tested_unit_takes(rng):
    """How many spares a unit takes on average, whose tests and repairs take
    time or miss failures: one for each failure a test finds."""
    mean = a_mean(rng)
    every = max(12, int(mean * 10 ** rng.uniform(-1, 0.2)))
    how = str(rng.choice(["fixed", "varying"]))
    kind, plan = a_tested_plan(rng, every, how)
    unit = kind(repairable.a_time(rng, mean, 3, one=True), **plan)
    system = Upgraded((unit, unit), True)
    until = int(every * rng.uniform(1, 12)) + 1
    while unit.due(until):
        until += 1
    dates = [t for t in range(1, until + 1) if unit.due(t)]
    found = system.chain(dates).follow([until], 1.0, [(t, t) for t in dates])
    rbd = RepairableRBD(ONE, {"a": unit.spec(1.0)})
    yield Answer(
        SAID + "spares_demand mean",
        lambda: rbd.spares_demand(float(until))["a"].mean,
        found.count("corrective")[0],
    )


def onwards(unit: ByAge, start, times):
    """A ``unit``'s state at each time, and how fast it changes then, from
    its ``start``: the state's chances at 0 (``None``: new)."""
    top = float(times.max()) * (1 + 1e-9) + 1e-9
    A, first = unit.solved(top)
    if start is not None:
        first = np.zeros_like(first)
        first[0] = start
        for j in range(1, len(first)):
            first[j], _ = moved(A, first, j - 1, unit.part)
    parts = [unit.part_at(t) for t in times]
    return np.array(
        [moved(A, first, j, t - j * unit.part) for j, t in zip(parts, times)]
    ).transpose(1, 0, 2)


@drawn("the state's delay equations on either side of the upgrade (by_age)")
def replaced_by_age_across_an_upgrade(rng):
    """A unit replaced at an age, upgraded at a time to another life, the
    unit in service then replaced as at its age: from new, and from a repair
    that has gone on for some time and may do so past the upgrade."""
    for found_down in (False, True):
        yield from upgraded_by_age(rng, found_down)


def upgraded_by_age(rng, found_down):
    mean = a_mean(rng)
    age = mean * 10 ** rng.uniform(-0.8, 0.5)
    share = 10 ** rng.uniform(-1 if found_down else -3, 0)
    repair = repairable.a_time(rng, mean * share, 2, one=True)
    if found_down:
        repair = Stages(((1.0, 3, 3 / (mean * share)),))
    time = None
    if rng.random() < 0.7:
        time = repairable.a_time(
            rng, mean * 10 ** rng.uniform(-1.5, -0.3), 3, one=True
        )
    old, new = (
        ByAge(repairable.a_life(rng, m, 2), repair, age, time)
        for m in (mean, mean * float(rng.uniform(1.2, 4)))
    )
    at = float(age * rng.uniform(0.1, 2.5))
    if found_down:
        at = min(at, float(repair.mean * rng.uniform(0.2, 1)))
    before = np.sort(at * rng.uniform(0.01, 1, 2))
    later = np.sort(age * 10 ** rng.uniform(-2, 0.4, 3))
    k, m = (equations(unit.life)[0].shape[0] for unit in (old, new))
    state, first = None, None
    if found_down:
        down_for = float(repair.mean * rng.uniform(0.2, 1.5))
        state = {"a": NodeState(alive=False, down_for=down_for)}
        first = np.zeros(old.solved(age)[1].shape[1])
        for chance, (_, left) in repair.begins(down_for):
            first[k + repair.routes[0][1] - left] = chance
    own, own_change = onwards(old, first, np.r_[before, at])
    # Those up are replaced: the rest go on with their repair or their task.
    here, busy = own[-1], own.shape[1] - k - len(COUNTS)
    up, start = here[:k].sum(), np.zeros(m + busy + len(COUNTS))
    start[m:] = here[k:]
    start[m + busy + 1] += up
    if time:
        first = m + equations(repair)[0].shape[0]
        start[first : m + busy] += up * equations(time)[1]
    # (Also at the very instants of the upgrade and of the next replacement.)
    since = np.r_[later, 0.0, age]
    after, change = onwards(new, start, since)
    if not time:
        anew = onwards(new, None, since)
        after, change = after + up * anew[0], change + up * anew[1]
    found = np.vstack([own[:-1, k:], after[:-2, m:]])
    spec = old.spec()
    spec["preventive"].setdefault("duration", "instant")
    spec["upgrade"] = {"at": at, "reliability": new.model()}
    counts = dict(zip(COUNTS, found[:, busy:].T))
    counts["planned outages"] = counts["preventive"] * bool(time)
    t = np.r_[before, at + since]
    back, down, fails = np.hstack(
        [
            coming_and_going(own_change[:-1], k, bool(time)),
            coming_and_going(change, m, bool(time)),
        ]
    )
    lasts = np.r_[own[:-1, :k].sum(axis=1), after[:, :m].sum(axis=1)]
    rbd = RepairableRBD(ONE, {"a": spec})
    yield Answer(
        SAID + "failure_frequency",
        lambda: rbd.failure_frequency(t, state=state),
        fails,
    )
    yield Answer(
        SAID + "availability_rate rate",
        lambda: rbd.availability_rate(t, state=state).rate,
        back - down,
        size=as_a_slope(back + down, lasts, t, age),
    )
    yield from compared(
        rng,
        RepairableRBD(ONE, {"a": spec}),
        np.r_[before, at + later],
        found[:, :busy].sum(axis=1),
        counts,
        state,
    )


PLAYS = 4000


@drawn("played one unit at a time, by the guide's words")
def kept_until_it_comes_out(rng):
    """A unit of a Weibull life replaced at an age, upgraded at a time to
    another life, the unit in service then kept until it fails or comes to
    the age: how often it fails and is replaced, and how long it is up."""
    mean = a_mean(rng)
    shape = float(rng.uniform(0.8, 4))
    old, new = mean, mean * float(rng.uniform(1.5, 5))
    age = float(mean * rng.uniform(0.3, 1.5))
    mends, takes = (mean * 10 ** rng.uniform(-1.5, -0.3) for _ in "ab")
    at = float(mean * rng.uniform(0.2, 3))
    until = at + float(mean * rng.uniform(0.5, 3))
    # Each play is a column: when its unit was put in, and what is counted.
    t = np.zeros(PLAYS)
    up, fails, tasks = np.zeros((3, PLAYS))
    while (t < until).any():
        scale = np.where(t < at, old, new)
        life = scale * rng.weibull(shape, PLAYS)
        ends = np.minimum(t + np.minimum(life, age), until)
        up += np.maximum(ends - t, 0.0)
        going = ends < until
        failed = going & (life < age)
        fails += failed
        tasks += going & ~failed
        off = np.where(failed, mends, takes) * rng.exponential(size=PLAYS)
        t = np.where(going, ends + off, until)
    spec = {
        "reliability": surv.Weibull.from_params([old, shape]),
        "repairability": surv.Exponential.from_params([1 / mends]),
        "preventive": {
            "policy": "age",
            "interval": age,
            "duration": surv.Exponential.from_params([1 / takes]),
        },
        "upgrade": {
            "at": at,
            "reliability": surv.Weibull.from_params([new, shape]),
            "replace_in_service": False,
        },
    }
    rbd = RepairableRBD(ONE, {"a": spec})
    events = functools.cache(lambda: rbd.expected_events(until))
    for what, played in (
        ("node_failures", fails),
        ("node_preventive", tasks),
        ("node_downtime", until - up),
    ):
        yield Answer(
            f"{SAID}expected_events {what}",
            lambda what=what: getattr(events(), what)["a"],
            played.mean(),
            standard_error=max(played.std(ddof=1), 0.1) / math.sqrt(PLAYS),
        )


@drawn(HOW)
def of_an_age_and_then_upgraded(rng):
    """A unit tested in no time, up at its last test and of an age now, and
    upgraded later, replaced then or kept."""
    for kept in (False, True):
        mean = a_mean(rng)
        every = max(12, int(mean * 10 ** rng.uniform(-1, 0.3)))
        old, new = (
            Unit(
                replace(repairable.a_life(rng, m, 3, one=True), never=0.0),
                tested=(every, every, None, 1.0, 1),
            )
            for m in (mean, mean * float(rng.uniform(1.2, 4)))
        )
        since = int(rng.integers(1, every))
        # Put in before its last test, or since: failed unseen by now maybe.
        age = since + float(rng.choice([-0.5 * since, mean * rng.random()]))
        known = max(age - since, 0.0)
        lasts = old.life.outlasts(age) / old.life.outlasts(known)
        if not known:
            lasts *= 1 - old.life.at_once
        start = {
            (0, 0, False, own): lasts * chance
            for chance, own, _ in old.new(age)
        }
        start[0, 0, False, ("hidden", True)] = 1 - lasts
        at = int(every * rng.uniform(0.1, 3)) + 1
        at += (since + at) % every == 0
        until = at + 2 * every
        steps = np.unique(np.r_[rng.integers(1, until, 5), until])
        steps = steps[((steps + since) % every > 0) & (steps != at)]
        dates = [
            (t, every) for t in range(1, until + 1) if (t + since) % every == 0
        ]
        found = (
            Upgraded((old, new), kept)
            .chain([every], start)
            .follow(
                steps, 1.0, sorted([*dates, (at, "upgrade")], key=first_of)
            )
        )
        spec = old.spec(1.0)
        spec["upgrade"] = {
            "at": float(at),
            "reliability": new.life.model(),
            "replace_in_service": not kept,
        }
        rbd, t = RepairableRBD(ONE, {"a": spec}), steps.astype(float)
        state = {"a": NodeState(age=age, since_scheduled=float(since))}
        yield Answer(
            SAID + "point_unavailability from an age",
            lambda rbd=rbd, t=t, state=state: rbd.point_unavailability(
                t, state=state
            ),
            found.probability(lambda s: s[3][0] != "up"),
        )
        for name in ("failures", "downtime"):
            yield Answer(
                f"{SAID}expected_events node_{name} from an age",
                lambda rbd=rbd, t=t, state=state, name=name: getattr(
                    rbd.expected_events(t, state=state), "node_" + name
                )["a"],
                found.count(name),
            )
