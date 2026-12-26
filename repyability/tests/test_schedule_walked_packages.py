"""Random packages on random duties, walked visit by visit by the guide's words
and not the code's: which visits are held, covered, joined to another, done at
a shutdown, put off, left out, and past their limit, with windows in days, by
use and as shares, and restarts, all on one duty or some on another (UC-91 to
UC-93, UC-193 to UC-196 and UC-198 of ``repyability/schedule/README.md``).
The duties, meters and limits are ``test_schedule_walked.py``'s."""

import json
import random

import pytest

from repyability.schedule import Package, Recurrence, Strategy, Usage

from .test_schedule_walked import (
    DAY,
    DAYS,
    END,
    NEAR,
    READINGS,
    ByDays,
    ByUse,
    Duty,
    Met,
    Meter,
    Most,
    around,
    date,
)

#: The last day asked for: what the visits near it are covered by is known.
LAST = 105


class Walked:
    """A package as it is walked: its limit, its links, and its visits."""

    def __init__(self, name, limit, most):
        self.name, self.limit, self.most = name, limit, most
        self.covered_by, self.joins, self.needs = [], [], []
        self.last = None  # when it was last done
        self.met, self.number = None, 1
        self.visits, self.held = [], []

    def in_window(self, t, due, late_only=False):
        """Whether a visit at ``t`` is in the window of what is due at
        ``due``, or at least not too late for it."""
        lies = self.limit.lies(t)
        if due < 0:  # overdue: from the first day on
            return t // DAY == 0 or lies <= 0
        return lies == 0 or (late_only and lies < 0)

    def place(self, t):
        """What becomes of the visit due at ``t``: its status, the package
        it goes to and when that visit is."""
        own = max(t // DAY, 0)

        def may(at, late_only=False):
            past = any(one.past(at) for one in self.most)
            return self.in_window(at, t, late_only) and (
                at // DAY == own or not past
            )

        last = None if self.last is None else self.last // DAY
        if self.needs:
            found = [
                (at // DAY, -k, at, p.name)
                for k, p in enumerate(self.needs)
                for at in p.held
                if may(at, True) and (last is None or at // DAY > last)
            ]
            if not found:
                return "unplaced", None, None
            *_, at, name = max(found, key=lambda x: x[:2])
            return "needs", name, at
        for status, others in (
            ("covered", self.covered_by),
            ("joined", self.joins),
        ):
            found = [
                (abs(at // DAY - t // DAY), at // DAY, k, at, p.name)
                for k, p in enumerate(others)
                for at in p.held
                if may(at)
                # Counting again from each visit, none goes back to the last.
                and not (
                    self.limit.resets
                    and last is not None
                    and at // DAY <= last
                    and at // DAY < t // DAY
                )
            ]
            if found:
                *_, at, name = min(found, key=lambda x: x[:3])
                return status, name, at
        return "held", None, None

    def moved(self, day):
        """What becomes of a visit put off to ``day``, as ``place``: done
        with one there that it needs, that covers it or that it joins."""
        for status, others in (
            ("needs", self.needs),
            ("covered", self.covered_by),
            ("joined", self.joins),
        ):
            for p in others:
                for at in p.held:
                    if at // DAY == day:
                        return status, p.name, at
        return "deferred", None, None

    def again(self):
        """Start again from where the package was told to."""
        met = self.met
        meter = getattr(self.limit, "meter", None)
        jumps = meter is not None and meter.jumps
        read = met.read.get("starts" if jumps else "hours")
        self.limit.restart(met.at, read, met.number)
        self.last, self.number = met.at, met.number
        for one in self.most:
            one.since = met.at // DAY if one.meter is None else read
        met.at = None

    def walk(self):
        by_use = any(unit == "use" for unit, _ in self.limit.window.sides)
        while True:
            t = self.limit.next()
            if self.met is not None and self.met.restarts(t):
                self.again()
                continue
            # (Work due long after may be done early, at a stop it needs.)
            if t is None or t >= 4 * END:
                return
            own, move = t if t >= 0 else 0, None
            if self.met is not None and t < DAYS * DAY:
                move = self.met.visit(t, self.limit.named())
            if move == "skipped":
                there = int(own // DAY)
                self.visits.append(
                    (self.number, int(t // DAY), there, move, None, False)
                )
                self.number += 1
                self.limit.skip(t)
                continue
            if move is None:
                status, by, at = self.place(t)
            else:
                status, by, at = self.moved(move)
                if at is None or not by_use:
                    own = move * DAY
                    at = None
            done = own if at is None else at
            if at is not None and not by_use:
                # In days: on its own day when due, on another at its start.
                there = at // DAY
                done = own if there == t // DAY else there * DAY
            past = any(one.past(done) for one in self.most)
            self.visits.append(
                (
                    self.number,
                    int(t // DAY),
                    int(done // DAY),
                    status,
                    by,
                    past,
                )
            )
            self.number += 1
            if status != "covered":
                self.held.append(done)
            if self.last is None or done >= self.last:
                self.last = done
                for one in self.most:
                    one.since = one.now(done)
            kept = t if t >= 0 else 0
            self.limit.done(self.last if self.limit.resets else kept)


def package(rng, k, meters, before):
    """A random package that may go with those ``before`` it, and it as it
    is walked."""
    name, kw = f"p{k}", {}
    resets = rng.choice([None, True, False, "window", "due"])
    counts_on = True if resets is None else resets
    meter = rng.choice([*meters, "days"])
    if meter == "days":
        every, day = rng.randint(5, 50), rng.randint(0, 20)
        rule = Recurrence.every(every, "days", date(day))
        limit = ByDays(every, day, 10 * DAYS, counts_on)
        never = True
    else:
        every = rng.randint(10, 60)
        if meter == "hours":
            every = round(rng.uniform(40, 700), 1) + 0.037
        never = rng.random() < 0.4
        first = (
            READINGS[meter] + rng.randint(1, 60) + 0.0137 * (meter == "hours")
        )
        rule = Usage(every, meter, first=first if never else None)
        limit = ByUse(meters[meter], every, first, counts_on)
    kw["window"], limit.window = around(rng, rule, limit, never)
    since = None
    if not never:
        since = READINGS[meter] - rng.randint(0, 100)
        kw["last_done_reading"] = since
        limit.due = since + every
        if isinstance(resets, str):
            # What it was due at when it was last done.
            near = rng.choice([-40, -5, 0, 5, 40])
            kw["last_due_reading"] = limit.due = since + near
            day = (near < 0) - (near > 0)
            limit.go_on(since, limit.window.lies(day, -near))
    most = []
    if rng.random() < 0.4:
        most, kw["limit"] = [Most(rng.randint(10, 60))], []
        kw["limit"].append(most[0].most)
        if not never:
            some = int(every * rng.uniform(0.9, 1.6)) + 0.0123
            most.append(Most(some, meters[meter], since))
            kw["limit"].append(Usage(some, meter))
    made = Walked(name, limit, most)
    if rng.random() < 0.4:
        made.met = Met(rng, 0.15, meters, [limit])
    for link in ("joins", "needs"):
        if before and rng.random() < (0.4 if link == "joins" else 0.2):
            others = rng.sample(before, rng.randint(1, len(before)))
            kw[link] = [p.name for p in others]
            setattr(made, link, others)
    return made, dict(name=name, every=rule, resets=resets, **kw)


def strategy(rng, duties):
    """Two to four random packages, the bigger first, each on one of the
    ``duties`` (its meters and its forecast); them as they are walked; and
    the forecasts, as given."""
    walked, given, usage = [], [], {}
    for k in range(rng.randint(2, 4)):
        meters, forecast = rng.choice(duties)
        made, kw = package(rng, k, meters, walked)
        usage[made.name] = forecast
        kw["covers"] = []
        for bigger, its in zip(walked, given):
            if rng.random() < 0.5:
                its["covers"].append(kw["name"])
                made.covered_by.append(bigger)
        walked.append(made)
        given.append(kw)
    if len(duties) == 1:
        usage = duties[0][1]
    return Strategy([Package(**kw) for kw in given]), walked, usage


def duty(rng):
    """A random duty's meters, as they are walked, and its forecast."""
    made = Duty(rng)
    meters = {
        name: Meter(READINGS[name], getattr(made, name), name == "starts")
        for name in made.plan.meters()
    }
    if made.weight < 1.0:
        meters.pop("starts", None)  # an expected count, not a number
    return meters, made.forecast


def seen(visits):
    return [
        (
            v.number,
            (v.due - DATE).days,
            (v.date - DATE).days,
            v.status,
            v.by,
            v.past_limit,
        )
        for v in visits
    ]


DATE = Recurrence.on([date(0)]).given[0]


@pytest.mark.parametrize("seed", range(6))
def test_random_packages_on_random_duties(seed):
    rng = random.Random(1_000 + seed)
    count = {}
    for _ in range(40):
        duties = [duty(rng) for _ in range(rng.choice([1, 1, 2]))]
        for _ in range(5):
            made, walked, usage = strategy(rng, duties)
            again = Strategy.from_dict(json.loads(json.dumps(made.to_dict())))
            assert again == made
            for each in walked:
                each.walk()
            changes = {}
            for each in walked:
                asked = each.met.asked() if each.met is not None else {}
                for what, value in asked.items():
                    changes.setdefault(what, {})[each.name] = value
            plan = made.visits(date(0), date(LAST), usage=usage, **changes)
            for each in walked:
                want = [v for v in each.visits if v[2] <= LAST]
                assert seen(plan.visits[each.name]) == want, each.name
                for v in want:
                    kind = v[3] + " past" * v[5]
                    count[kind] = count.get(kind, 0) + 1
    assert (
        min(
            count[kind]
            for kind in (
                *("held", "covered", "joined", "needs", "unplaced"),
                *("deferred", "skipped"),
            )
        )
        > 25
    ), count
    assert count["held past"] > 5 and NEAR < 1e-3
