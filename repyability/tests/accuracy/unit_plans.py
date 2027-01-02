"""One unit's plan: what it costs and earns by period, and by the calendar;
how far that may go; the best time between its tasks; and how it has gone
against the plan.

A unit whose times are made of stages is followed from state to state
(``chain.Chain``, on a calendar ``kept.Kept``), and one of any life through
each unit put in (``tended``) or by its renewals (``lives``).
"""

import copy
import functools
import json
import math
import signal
from collections import Counter
from dataclasses import dataclass, fields, replace
from datetime import date, timedelta
from typing import Dict

import numpy as np
import surpyval as surv
from scipy import special, stats

from repyability import NodeState, Timeline, ValueSchedule, value_plan
from repyability.maintenance import (
    AgePolicy,
    BlockPolicy,
    ImperfectRepair,
    Inspection,
    OnRule,
    Prices,
    UnitPlan,
)
from repyability.schedule import (
    CalendarContext,
    Recurrence,
    Task,
    UsageForecast,
)
from repyability.tests.accuracy.by_rule import a_rule
from repyability.tests.accuracy.calendar import (
    YEAR,
    Plant,
    a_year,
    clock,
    of_money,
    the_days,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.forecasts import SINCE, Asked
from repyability.tests.accuracy.kept import Kept, lasted
from repyability.tests.accuracy.lives import (
    a_life,
    drawn_again,
    few_digits,
    replacements,
)
from repyability.tests.accuracy.money import an_amount
from repyability.tests.accuracy.on_site import DAY, said
from repyability.tests.accuracy.repairable import a_life as staged_life
from repyability.tests.accuracy.repairable import a_time
from repyability.tests.accuracy.schedules import discounted_sum
from repyability.tests.accuracy.single_parts import a_rate
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import Stages, Unit

FOLLOWED = "its states followed through each run and stop (kept.Kept)"
#: How many runs a simulated value is given (each takes milliseconds).
RUNS = 150
#: And how many of our own its spread is judged by.
PLAYED = 200


def as_ours(given, own, least: float):
    """The standard error to hold a mean to: the one ``given`` with it, but
    not far from our ``own``, as one too large would excuse any mean, and
    runs that all missed what seldom happens give one too small; and with it
    the ``least`` that one run more or less may bring."""
    return np.hypot(np.clip(given, own / 1.5, 1.5 * own), least)


def in_range(draw, rng):
    """What ``draw`` makes of ``rng``, drawn again until its planned work is
    as far ``apart``, in mean lives, as the standard's range has it."""
    while True:
        found = draw(rng)
        if all(0.01 <= apart <= 10 for apart in found.apart):
            return found


class OnACalendar:
    """A unit's plan on a plant's calendar, as a user gives it, and the same
    unit ``kept`` there: on the plant's shifts or at all times, mended as it
    fails or as a test finds it failed, and perhaps replaced on dates."""

    def __init__(self, rng):
        while True:
            self.plant = plant = Plant(rng, days=(20, 350))
            self.clock = str(rng.choice(["hours", "days"]))
            self.step = step = {"hours": 1.0, "days": 1 / 24}[self.clock] / 4
            hours = plant.working.added["hours"][plant.begin : plant.end]
            self.shifts = bool(rng.random() < 0.6)
            running = 4 * hours if self.shifts else np.ones(hours.size)
            if running.sum() > 80:
                break
        self.changes = bool(np.ptp(running) > 1e-9)
        self.asked = Asked(rng, plant)
        self.ends = self.asked.ends - plant.begin
        lives = float(np.exp(rng.uniform(np.log(0.05), np.log(8))))
        mean = running.sum() * step / lives
        kinds = ["mended", "on a rule", "every so long", "tested"]
        if plant.by_runs or not self.shifts:
            kinds.append("every so much")
        self.kind = str(rng.choice(kinds))
        # (A mixture on a duty, or replaced on dates, is refused.)
        one = self.shifts or self.kind not in ("mended", "tested")
        life = staged_life(rng, mean, most=4, one=one)
        short = mean * float(10 ** rng.uniform(-5, 0))
        repair = off = None
        if rng.random() < 0.6:
            repair = a_time(rng, short, most=2, one=True)
        if self.kind != "mended" and rng.random() < 0.5:
            off = a_time(rng, short / 2, most=2, one=True)
        age = mean * float(rng.choice([0.0, rng.uniform(0, 1.5)]))
        if self.kind == "tested" and self.changes:
            age = 0.0  # (one in use, tested on shifts, is refused)
        self.prices = {name: an_amount(rng) for name in ("repair", "replace")}
        self.prices["downtime"] = an_amount(rng) / mean
        self.price = an_amount(rng)
        tasks, done = (), np.zeros(0, int)
        if self.kind != "mended":
            task, done = self.a_task(rng, running, off)
            tasks = (task,)
            if getattr(task, "offset", None):
                age = 0.0  # (one in use has its tests from its last)
        self.plan = UnitPlan(
            life.model(),
            "instant" if repair is None else repair.model(),
            tasks=tasks,
            prices=Prices(**self.prices),
        )
        self.state = None
        if age:
            # On a duty of one share, an age is in the calendar's time.
            pace = 1.0 if self.changes else running[0]
            tested = 0.0 if self.kind == "tested" else None  # just now
            self.state = {
                "unit": NodeState(age=age / pace, since_scheduled=tested)
            }
        at_once = repair is None and off is None
        steady = not self.changes or (
            self.kind in ("mended", "every so much") and at_once
        )
        # (One that may be dead on arrival is simulated if it is replaced on
        # dates; one tested, unless each is one of a plain life in the end,
        # and each test over by the next.)
        whole = self.kind == "mended" or not life.at_once
        if self.kind == "tested":
            whole = whole and not life.never and len(life.routes) == 1
            if off is not None:
                whole = whole and off.outlasts(tasks[0].interval) < 1e-12
        self.exact = steady and whole
        tested = (1, 1, off, 1.0, 1) if self.kind == "tested" else None
        replaced = (1, off) if tasks and not tested else None
        unit = Unit(life, repair, replaced, tested=tested, age=age)
        self.kept = Kept(unit, running, done, step)
        #: The time it runs between two tasks, on average, in mean lives.
        self.apart = []
        if done.size > 1:
            ran = running[done[0] : done[-1]].sum() * step
            self.apart = [ran / (done.size - 1) / mean]
        # The dearest thing there is: a long repair, once a test finds it.
        down = 3 * repair.mean if repair else 0.0
        if self.kind == "tested":
            down += np.diff(done, prepend=0, append=running.size).max() * step
        failed = self.prices["repair"] + self.prices["replace"]
        failed += self.prices["downtime"] * down
        self.dearest = max(failed, self.price)

    def a_task(self, rng, running, off):
        """A task as the plan has it, and the quarters it is done at."""
        plant, total, step = self.plant, running.size, self.step
        more = {"cost": self.price}
        if off is not None:
            more["duration"] = off.model()
        if self.kind == "on a rule":
            days = the_days(14)
            first = plant.first + SINCE
            while True:
                rule = a_rule(rng, days, least=3)
                at = int(rng.choice([0, rng.integers(DAY)]))
                falls = rule.falls(rule.anchor, first, first + plant.long + 1)
                if 0 < falls.size < 60:
                    break
            done = plant.site.when(falls - SINCE, at) - plant.begin
            done = np.unique(done[(done > 0) & (done < total)])
            return OnRule(rule.given, at=clock(at), **more), done
        share = float(np.exp(rng.uniform(np.log(1 / 30), np.log(0.9))))
        if self.kind != "every so much" and not (
            self.kind == "tested" and not self.changes and rng.random() < 0.3
        ):
            every = max(int(total * share), 1)
            first = every
            policy = BlockPolicy
            if self.kind == "tested":
                policy = Inspection
                if rng.random() < 0.4:
                    first = int(rng.integers(1, every + 1))
                    more["offset"] = first * step
            done = np.arange(first, total, every)
            return policy(interval=every * step, **more), done
        on = running > 0
        ran, pace = np.cumsum(on), float(running.max())
        every = max(int(ran[-1] * share), 1)
        stops = ran[:-1][on[:-1] & ~on[1:]]
        if stops.size and rng.random() < 0.7:
            # One is due just as a run stops, and all where they are alike.
            many = int(rng.choice(stops))
            parts = np.flatnonzero(many % np.arange(1, many + 1) == 0) + 1
            every = int(parts[np.argmin(np.abs(np.log(parts / every)))])
        done = np.searchsorted(ran, np.arange(every, ran[-1] + 1, every))
        done = done[done + 1 < total] + 1
        policy = Inspection if self.kind == "tested" else BlockPolicy
        more["basis"] = "operating"
        return policy(interval=every * step * pace, **more), done

    def usage(self):
        """The calendar, with the unit's shifts if it is on any."""
        plant = self.plant
        ends = said(*plant.start), said(*plant.stop)
        frame = UsageForecast.calendar(*ends, time_zone=plant.site.zone)
        duty = {"unit": plant.forecast()} if self.shifts else {}
        return CalendarContext(frame, duty, unit=self.clock)


@drawn(FOLLOWED)
def a_unit_s_plan_by_month(rng):
    """What fails, is mended, replaced and tested in each month (or week, or
    quarter), how long the unit is down, and what that costs then and is
    worth today, on a plant that stands at times."""
    unit = in_range(OnACalendar, rng)
    discount, rises, net = of_money(rng)
    rate = float(np.log1p(net)) / (YEAR * DAY)
    prices, kept, ends = unit.prices, unit.kept, unit.ends
    seen, now = kept.by_period(ends), kept.by_period(ends, rate)

    def bill(seen):
        cost = (prices["repair"] + prices["replace"]) * seen["corrective"]
        work = "inspections" if unit.kind == "tested" else "preventive"
        cost = cost + unit.price * seen.get(work, 0.0)
        return cost + prices["downtime"] * seen.get("downtime", 0.0)

    method = str(rng.choice(["events_by_period", "failures_by_period"]))
    runs = 20 if unit.exact else RUNS

    @functools.cache
    def asked(**more):
        """Its events, and with ``cost`` what they cost too."""
        ask = functools.partial(
            getattr(unit.plan, method),
            unit.usage(),
            unit.asked.period,
            year_start=unit.asked.year_start,
            state=unit.state,
            mc_samples=runs,
            seed=1,
            **more,
        )
        return in_time(ask, 60)

    priced = {"cost": True, "discount": discount, "escalation": rises}
    counts = {
        "system_failures": "failures",
        "system_planned_outages": "planned outages",
        "system_downtime": "downtime",
        "system_planned_downtime": "planned downtime",
        "node_failures": "failures",
        "node_corrective": "corrective",
        "node_preventive": "preventive",
        "node_inspections": "inspections",
        "node_downtime": "downtime",
    }
    errors = functools.cache(functools.partial(spread, kept, ends))

    def event(field):
        found = getattr(
            asked(**priced if not unit.exact else {}).events, field
        )
        return found["unit"] if field.startswith("node") else found

    said = f"UnitPlan.{method} "
    for field, count in counts.items():
        right = seen.get(count, np.zeros(ends.size))
        size = measured(right)
        if count == "planned downtime":
            # (Worked out as all of it less what is not planned.)
            size = np.maximum(size, 1e-6 * np.sum(seen.get("downtime", 0)))
        yield Answer(
            said + field,
            functools.partial(event, field),
            right,
            size=size,
            standard_error=None if unit.exact else errors(count),
        )
    cost, npv = bill(seen), bill(now)

    @functools.cache
    def spreads(whole, now):
        """The standard error of the mean of so many runs of our own."""
        work = "work"
        paid = {"corrective": prices["repair"] + prices["replace"]}
        paid[work], fall = unit.price, rate if now else 0.0

        def added(t):
            per = prices["downtime"] * unit.step
            return per * (-np.expm1(-fall * t) / fall if fall else t)

        runs = kept.played(np.random.default_rng(1), PLAYED)
        found = runs.paid(ends, paid, lambda t: np.exp(-fall * t))
        found = found + runs.lost(ends, added)
        found = found.sum(axis=0) if whole else found
        return np.std(found, axis=-1) / math.sqrt(RUNS)

    def off_by(whole, now, _):
        money = asked(**priced).present if now else None
        money = money or asked(**priced).cost
        found = money.standard_error
        if whole:
            found = np.std(money.samples.sum(axis=0)) / math.sqrt(RUNS)
        # (One more of the dearest thing in one run is a cost no run met.)
        return as_ours(found, spreads(whole, now), unit.dearest / RUNS)

    years = float(ends[-1]) / (DAY * YEAR)
    for field, right in (
        ("cost", cost),
        ("expected_npv", npv),
        ("npv", npv.sum()),
        ("eac", a_year(npv.sum(), net, years)),
    ):
        whole = np.ndim(right) == 0
        error = functools.partial(off_by, whole, field != "cost")
        if field == "eac":
            error = functools.partial(
                lambda _: off_by(True, True, _) * a_year(1.0, net, years)
            )
        yield Answer(
            said + field,
            functools.partial(
                lambda field: (
                    asked(**priced).cost.mean
                    if field == "cost"
                    else getattr(asked(**priced), field)
                ),
                field,
            ),
            right,
            standard_error=None if unit.exact else error,
        )


class Owned:
    """A unit's plan valued by itself, in the time of its models, and the
    same unit ``kept`` a step at a time: mended, perhaps replaced or tested
    every so long, new or of an age; with its prices and how they grow, what
    it earns, what it is worth at the end, and when it is given up."""

    def __init__(self, rng, recorded: bool = False, logged: bool = False):
        self.steps = steps = 12 * int(rng.integers(6, 85))
        mean = float(1000 * 10 ** rng.uniform(-1, 2))
        lives = float(10 ** rng.uniform(-1, 2))
        self.step = step = few_digits(mean * lives / steps)
        self.horizon = steps * step
        # (A run's record shows no test, and no replacement in no time.)
        kinds = ["mended", "replaced", "tested"][: 2 if recorded else 3]
        kind = str(rng.choice(kinds))
        share = 1.0
        if rng.random() < 0.25:
            share = few_digits(float(rng.uniform(0.2, 1)))
        # (A mixture on a duty, replaced on dates or tested is refused.)
        one = share < 1 or kind != "mended"
        life = staged_life(rng, mean, most=4, one=one)
        short = mean * float(10 ** rng.uniform(-5, 0))
        repair = off = None
        if logged or rng.random() < 0.7:
            repair = a_time(rng, short, most=3, one=True)
        if recorded or rng.random() < 0.5:
            off = a_time(rng, short / 2, most=3, one=True)
        least = max(math.ceil(steps / (50 * lives)), steps // 40)
        every = int(least * (steps / least) ** rng.random())
        age, since, before = 0.0, 0, 0
        self.state = None
        if rng.random() < 0.4:
            since = int(rng.integers(every)) * (kind != "mended")
            age, when = mean * float(rng.uniform(0, 1.5)), {}
            if kind != "mended":
                # It was put in since the last time, or it was in then.
                put_in = int(rng.integers(since + 1))
                if rng.random() < 0.5:
                    put_in = since
                when = {"since_scheduled": since * step}
                known = age if kind == "tested" and put_in == since else 0.0
                # (Not seen to have failed since, if a test alone shows it.)
                before = put_in if kind == "tested" else 0
                age = known + put_in * step * share
            self.state = NodeState(age=age / share, **when)
            age -= before * step * share
        self.end = steps
        if rng.random() < 0.3:
            self.end = int(rng.integers(steps // 4, steps))
        done = np.arange(every - since, self.end, every)
        self.price = an_amount(rng)
        self.prices = {
            name: an_amount(rng)
            for name in ("repair", "replace", "acquisition")
        }
        self.prices["downtime"] = an_amount(rng) / mean
        self.unit = unit = Unit(
            life,
            repair,
            (1, off) if kind == "replaced" else None,
            tested=(1, 1, off, 1.0, 1) if kind == "tested" else None,
            age=age,
        )
        running = np.full(self.end, share)
        done = done[: 0 if kind == "mended" else None]
        self.kept = Kept(unit, running, done, step, before)
        # What it earns, how its prices grow, and what it is worth at the end.
        self.rate, self.growth = a_rate(rng), 0.0
        if rng.random() < 0.5:
            self.growth = math.log1p(float(rng.uniform(-0.05, 0.1))) / 8760
        many = int(rng.integers(0, 4))
        self.turns = (
            np.sort(rng.choice(steps - 1, max(many - 1, 0), False)) + 1
        )
        self.turns = np.r_[0, self.turns].astype(int)
        self.earns = (
            an_amount(rng) / mean * rng.uniform(0.2, 2, self.turns.size)
        )
        self.earns *= many > 0
        self.worth, plain = 0.0, kind == "mended" and self.state is None
        self.varies = 0.0  # (what it is worth, from one run to another)
        salvage = None
        if rng.random() < 0.6:
            salvage = self.worth = an_amount(rng) * float(
                rng.choice([1, -0.2])
            )
            if plain and not logged and rng.random() < 0.6:
                salvage, self.worth, self.varies = self.by_age(
                    rng, an_amount(rng)
                )
        task = {"replaced": BlockPolicy, "tested": Inspection}.get(kind)
        length = "instant" if off is None else off.model()
        self.plan = UnitPlan(
            life.model(),
            "instant" if repair is None else repair.model(),
            tasks=(
                (task(every * step, cost=self.price, duration=length),)
                if task
                else ()
            ),
            prices=Prices(**self.prices),
            duty=share if share < 1 else None,
            salvage=salvage,
            escalation=self.growth or None,
            retire_at=self.end * step if self.end < steps else None,
        )

    def by_age(self, rng, new: float) -> tuple:
        """What a unit is worth at the end by its age, ``new`` at none: less
        by the same share each year, or by the same amount down to scrap, or
        all of it while it is under its guarantee and little after; and what
        that comes to on average, and its spread."""
        unit, share = self.unit, float(self.kept.running[0])
        end, cells = self.end, 2 * self.end
        while cells < 4096:
            cells *= 2
        # The age, on the clock, at which it changes: at the end of a cell.
        turns = int(rng.integers(1, end + 1))
        after = turns * self.step * share
        kind = str(rng.choice(["fades", "falls", "drops"]))
        scrap = new * float(rng.uniform(0, 0.3))

        def worth(age):
            if kind == "fades":
                return new * np.exp(-age / after)
            if kind == "falls":
                return np.maximum(new - (new - scrap) * age / after, scrap)
            return np.where(age < after, new, scrap)

        def moves(state):
            for rate, state_after, counts in unit.moves(state):
                if state[0] == "up":
                    rate = rate * share
                # A unit put in is one up after a repair, or after a failure.
                fails = state[0] != "up" or "corrective" in counts
                if state_after[0] == "up" and fails:
                    counts = {**counts, "put in": 1.0}
                yield rate, state_after, counts

        start: Counter = Counter()
        for chance, state, _ in unit.new():
            start[state] += chance
        chain = Chain(start, moves)
        length = end * self.step / cells
        put_in = chain.follow(range(cells + 1), length).count("put in")
        first = sum(c for state, c in start.items() if state[0] == "up")

        def averaged(n: int, power: int = 1) -> float:
            """By ``n`` cells, each unit put in at the middle of one (of
            its worth to a ``power``)."""

            def left(age):
                return worth(age) ** power * lasting(unit.life, age)

            middle = (np.arange(n) + 0.5) * end * self.step * share / n
            some = np.diff(put_in[:: cells // n])[::-1]
            return float(
                first * left(end * self.step * share) + some @ left(middle)
            )

        fine, coarse = averaged(cells), averaged(cells // 2)
        spread = math.sqrt(max(averaged(cells, 2) - fine**2, 0.0))
        return worth, (4 * fine - coarse) / 3, spread

    def options(self) -> dict:
        """What the package is asked with, but the periods."""
        earns = self.earns[0]
        if self.earns.size > 1:
            earns = ValueSchedule(self.turns * self.step, self.earns)
        return {
            "discount_rate": self.rate,
            "value_rate": earns,
            "state": self.state and {"unit": self.state},
        }

    def flows(self, ends, discounted: bool = True) -> Dict[str, np.ndarray]:
        """What each category comes to in each period, up to the steps
        ``ends``, costs above 0 too."""
        rate = self.rate if discounted else 0.0
        cuts = np.unique(np.r_[self.turns[1:], ends, self.end])
        cuts = cuts[cuts <= self.end]
        which = np.searchsorted(ends, cuts)

        def by_period(amounts):
            return np.bincount(which, amounts, len(ends))

        none = np.zeros(cuts.size)
        spent = self.kept.by_period(cuts, (rate - self.growth) * self.step)
        down = self.kept.by_period(cuts, rate * self.step).get(
            "downtime", none
        )
        times = np.r_[0, cuts] * self.step
        span = np.diff(-np.expm1(-rate * times) / rate if rate else times)
        earns = self.earns[np.searchsorted(self.turns, cuts) - 1]
        last = np.zeros(len(ends))
        last[which[-1]] = self.worth * math.exp(-rate * times[-1])
        paid = np.zeros(len(ends))
        paid[0] = self.prices["acquisition"]
        found = {
            "acquisition": paid,
            "value": by_period(earns * (span - down)),
            "salvage": last,
        }
        for category, count, price in (
            ("repair", "corrective", self.prices["repair"]),
            ("replace", "corrective", self.prices["replace"]),
            ("preventive", "preventive", self.price),
            ("inspection", "inspections", self.price),
            ("component_downtime", "downtime", self.prices["downtime"]),
        ):
            found[category] = by_period(price * spent.get(count, none))
        return found

    def runs(self, discounted: bool = True) -> Dict[str, np.ndarray]:
        """What some runs of our own come to: their ``value``, ``cost`` and
        ``npv``, but for what all of them have alike."""
        rate = self.rate if discounted else 0.0
        grown, ends = rate - self.growth, [self.end]
        played = self.kept.played(np.random.default_rng(1), PLAYED)
        step, prices = self.step, self.prices

        def added(rate, t):
            return -np.expm1(-rate * t) / rate if rate else t

        def earned(t):
            """What it has earned by a time, were it never down."""
            turns = np.r_[self.turns, self.steps]
            at = np.minimum(np.asarray(t)[:, None], turns) * step
            spans = np.diff(added(rate, at), axis=1)
            return spans @ self.earns

        value = -played.lost(ends, earned)[0]
        paid = {
            "corrective": prices["repair"] + prices["replace"],
            "work": self.price,
        }
        cost = played.paid(ends, paid, lambda t: np.exp(-grown * step * t))
        cost = cost + played.lost(
            ends, lambda t: prices["downtime"] * added(grown, t * step)
        )
        return {"value": value, "cost": cost[0], "npv": value - cost[0]}

    def repairs(self) -> np.ndarray:
        """What those runs pay for repairs, in today's money."""
        fall = (self.rate - self.growth) * self.step
        played = self.kept.played(np.random.default_rng(1), PLAYED)
        price = {"corrective": self.prices["repair"]}
        return played.paid([self.end], price, lambda t: np.exp(-fall * t))[0]


@drawn("its renewals, a small step at a time (lives.replacements)")
@drawn_again
def a_plan_for_any_life(rng):
    """The cash flows by period, up to 100 lives on, of a unit of any life
    replaced in no time: as it fails, and at an age or on dates."""
    life = a_life(rng, 1000 * 10 ** rng.uniform(-1, 2))
    step = few_digits(life.mean / 8)
    # (The widest lives take the smallest steps: those are not as far.)
    far = 2 if life.spread < 1.5 else 1.2
    ends = np.unique((8 * 10 ** rng.uniform(-0.9, far, 3)).astype(int) + 1)
    kind = str(rng.choice(["as it fails", "at an age", "on dates"]))
    every, tasks = None, ()
    failure, planned, bought = (an_amount(rng) for _ in range(3))
    if kind != "as it fails":
        every = max(1, int(8 * 10 ** rng.uniform(-1, 1)))
        policy = AgePolicy if kind == "at an age" else BlockPolicy
        tasks = (policy(interval=every * step, cost=planned),)
    earns, scrap = an_amount(rng) / life.mean, an_amount(rng)
    growth = math.log1p(float(rng.uniform(-0.02, 0.1))) / 8760
    growth *= rng.random() < 0.5
    rate = a_rate(rng)
    plan = UnitPlan(
        life.model(),
        "instant",
        tasks=tasks,
        prices=Prices(replace=failure, acquisition=bought),
        salvage=scrap,
        escalation=growth or None,
    )

    # (An amount is a difference of two of these.)
    good = functools.partial(replacements, agree=3e-8)

    def by(end: int, fall: float) -> tuple:
        """The failures and planned replacements up to a time."""
        if kind == "at an age":
            return good(life, end * step, 0.0, fall, every * step, step)
        whole, left = divmod(end, every) if every else (0, end)
        whole, left = (
            (whole, left)
            if left or not whole
            else (
                whole - 1,
                every,
            )
        )
        fails = np.array([0.0, 0.0])
        for k in range(whole):
            fails[0] += math.exp(-fall * k * every * step)
        fails[1] = math.exp(-fall * whole * (every or 0) * step)
        each = [0.0, good(life, left * step, 0.0, fall)[0]]
        if whole:
            each[0] = good(life, every * step, 0.0, fall)[0]
        dates = np.arange(1, whole + 1) * (every or 0) * step
        return float(fails @ each), float(np.exp(-fall * dates).sum())

    ask = functools.cache(
        lambda: plan.cash_flows(
            float(ends[-1] * step),
            periods=ends * step,
            discount_rate=rate,
            value_rate=earns,
        )
    )

    def column(category, name):
        found = np.zeros(ends.size)
        for row in ask():
            if row["category"] == category:
                found[row["period"] - 1] += abs(row[name])
        return found

    said = f"UnitPlan.cash_flows of any life {kind}, "
    for name, fall in (("present_value", rate), ("undiscounted", 0.0)):
        done = np.array([by(int(end), fall - growth) for end in ends]).T
        times = np.r_[0, ends] * step
        up = -np.expm1(-fall * times) / fall if fall else times
        last = scrap * math.exp(-fall * times[-1])
        for category, right in (
            ("replace", failure * np.diff(done[0], prepend=0.0)),
            ("preventive", planned * np.diff(done[1], prepend=0.0)),
            ("value", earns * np.diff(up)),
            ("salvage", last * (ends == ends[-1])),
            ("acquisition", bought * (ends == ends[0])),
        ):
            yield Answer(
                said + f"{category}, {name}",
                functools.partial(column, category, name),
                right,
                # (Each is a difference of sums right to some 1e-8.)
                size=np.maximum(right, 1e-4 * right.sum()),
            )


def measured(right: np.ndarray) -> np.ndarray:
    """What the amounts of the periods are measured by: themselves, but one
    with next to nothing in it by the last digits of them all, which is as
    well as the states followed here, or a sum less another, know it."""
    return np.maximum(np.abs(right), 1e-9 * np.abs(right).sum())


def lasting(life: Stages, age) -> np.ndarray:
    """The chance that a unit that works when it is put in lasts to
    ``age``."""
    never = life.never / (1 - life.at_once)
    lasts = sum(
        share * special.gammaincc(k, rate * np.asarray(age))
        for share, k, rate in life.routes
    )
    return never + (1 - never) * lasts / sum(
        share for share, *_ in life.routes
    )


@drawn("its states followed a step at a time (kept.Kept)")
def what_a_unit_s_plan_is_worth(rng):
    """The table of a unit's cash flows, by period and category, today's
    money and the money of the day."""
    unit = Owned(rng)
    parts = int(rng.choice([1, 2, 3, 4, 6, 12]))
    ends = np.arange(1, parts + 1) * (unit.steps // parts)
    periods = parts
    if rng.random() < 0.5:
        cut = rng.choice(unit.steps - 1, parts - 1, replace=False) + 1
        ends = np.r_[np.sort(cut), unit.steps].astype(int)
        periods = ends * unit.step
    state = unit.options()
    ask = functools.cache(
        lambda: unit.plan.cash_flows(unit.horizon, periods=periods, **state)
    )

    def column(category, name):
        found = np.zeros(ends.size)
        for row in ask():
            if row["category"] == category:
                found[row["period"] - 1] += row[name]
        return found if category in ("value", "salvage") else -found

    for name, discounted in (("present_value", True), ("undiscounted", False)):
        for category, right in unit.flows(ends, discounted).items():
            yield Answer(
                f"UnitPlan.cash_flows {category}, {name}",
                functools.partial(column, category, name),
                right,
                size=measured(right),
            )


@drawn("its states followed a step at a time (kept.Kept)")
def what_a_unit_s_runs_are_worth(rng):
    """The runs of a unit's plan, each worth what it earned less what it
    cost: what they come to on average."""
    unit = Owned(rng, recorded=True)
    asked, runs = unit.options(), 400
    ask = functools.cache(
        lambda: unit.plan.npv_distribution(
            unit.horizon, mc_samples=runs, seed=1, **asked
        )
    )
    dearest = max(unit.prices["repair"] + unit.prices["replace"], unit.price)

    own = functools.cache(unit.runs)

    def off_by(samples, field, discounted, _):
        """The standard error of a mean (one more of the dearest thing in
        one run may be a cost that no run met)."""
        spread = np.std(getattr(ask(), samples)) / math.sqrt(runs)
        ours = np.std(own(discounted)[field])
        if field == "npv":
            # (Our runs do not say how old the unit is at the end.)
            fall = unit.rate * discounted * unit.end * unit.step
            ours = np.hypot(ours, unit.varies * math.exp(-fall))
        return as_ours(spread, ours / math.sqrt(runs), dearest / runs)

    said = "UnitPlan.npv_distribution "
    for discounted, before in ((True, ""), (False, "undiscounted_")):
        found = {
            name: float(np.sum(amounts))
            for name, amounts in unit.flows([unit.steps], discounted).items()
        }
        value, left = found.pop("value"), found.pop("salvage")
        cost = math.fsum(found.values())
        for field, right, samples in (
            ("value", value, "value_samples"),
            ("cost", cost, "cost_samples"),
            ("npv", value - cost + left, "samples"),
        ):
            of = functools.partial(off_by, samples, field, discounted)
            field = "mean" if field == "npv" and discounted else before + field
            yield Answer(
                said + field,
                functools.partial(lambda field: getattr(ask(), field), field),
                right,
                standard_error=of,
            )


@dataclass(frozen=True)
class UpOrDown:
    """A unit up at 0 that fails at a constant rate and is mended at
    another, for a time ``until``."""

    fails: float
    mends: float
    until: float

    @functools.cached_property
    def chances(self) -> tuple:
        """``(number of failures, time down, chance)``: its runs, but the
        one with no failure, cut small. After the ``n``-th failure it has been
        up ``n`` times and down ``n - 1``, and is now up again or not."""
        found = []
        often = self.fails * self.until
        for n in range(1, int(often + 12 * math.sqrt(often) + 30)):
            most = min(
                stats.gamma.isf(1e-14, n, scale=1 / self.mends), self.until
            )
            edges = np.linspace(0, most, 4001)
            down = (edges[1:] + edges[:-1]) / 2
            up = self.until - down
            # Up again after n repairs; or in the n-th now.
            log = (
                n * np.log(self.fails * up)
                - special.gammaln(n + 1)
                - self.fails * up
                - self.mends * down
            )
            again = log + n * np.log(self.mends) + (n - 1) * np.log(down)
            again -= special.gammaln(n)
            now = log + np.log(n / up) + (n - 1) * np.log(self.mends * down)
            now -= special.gammaln(n)
            chance = (np.exp(again) + np.exp(now)) * most / 4000
            found.append((np.full(4000, n), down, chance))
        return tuple(np.concatenate(part) for part in zip(*found))


@drawn("closed forms: the time down of a unit that fails at a constant rate")
def how_far_a_unit_s_worth_may_go(rng):
    """How good and how bad the worth of a unit's plan may turn out: its
    percentiles, the chance that it is below a hurdle, and the mean of its
    worst cases; for a unit mended in some time, or in none and discounted."""
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    until = mean * float(10 ** rng.uniform(-0.3, 2))
    price, bought = an_amount(rng), an_amount(rng)
    runs, tail = 1000, float(rng.choice([0.01, 0.05, 0.1, 0.25]))
    share = float(rng.uniform(0, 1))
    prices = Prices(price * share, price * (1 - share), acquisition=bought)
    options = {}
    if rng.random() < 0.7:
        mends = 1 / (mean * float(10 ** rng.uniform(-3, 0)))
        lost, earns = an_amount(rng) / mean, 10 * an_amount(rng) / mean
        prices = replace(prices, downtime=lost)
        options["value_rate"] = earns
        fails, down, chance = UpOrDown(1 / mean, mends, until).chances
        worth = earns * (until - down) - lost * down - price * fails
        worth = np.r_[worth, earns * until] - bought
        chance = np.r_[chance, math.exp(-until / mean)]
        repair = surv.Exponential.from_params([mends])
    else:
        # The rate of a year, and the time in years.
        rate = float(rng.uniform(0.01, 0.2))
        until, fails = until / mean, 1.0
        options["discount_rate"], mean = rate, 1.0
        spent, most = discounted_sum([(fails, price)], until, rate)
        worth, chance = -bought - spent, np.diff(most, prepend=0.0)
        repair = "instant"
    order = np.argsort(worth)
    worth, chance = worth[order], np.maximum(chance[order], 0.0)
    below = np.cumsum(chance)
    below, size = below / below[-1], np.ptp(worth)
    chance = np.diff(below, prepend=0.0)
    plan = UnitPlan(
        surv.Exponential.from_params([1 / mean]), repair, prices=prices
    )
    k = int(np.searchsorted(below[:-2], rng.uniform(0.02, 0.9)))
    # (Between what it may be, not at a sum that runs do come to.)
    hurdle = float(worth[k] + worth[k + 1]) / 2
    ask = functools.cache(
        lambda: plan.npv_distribution(
            until, mc_samples=runs, seed=1, hurdle=hurdle, tail=tail, **options
        )
    )

    def by(x) -> float:
        """The chance of a worth of at most ``x``."""
        k = np.searchsorted(worth, x, "right")
        return float(below[k - 1]) if k else 0.0

    def of_all(share) -> float:
        return math.sqrt(max(share * (1 - share), 1 / runs) / runs)

    said, right = "UnitPlan.npv_distribution ", by(hurdle)
    yield Answer(
        said + "probability_below_hurdle",
        lambda: ask().probability_below_hurdle,
        right,
        standard_error=of_all(right),
    )
    for share in (0.1, 0.5, 0.9, float(rng.uniform(0.01, 0.99))):

        def reached(share=share) -> float:
            """The share of all it may be that is up to its percentile (or
            the share asked for, if both sides of that worth hold it)."""
            found = ask().percentile(100 * share)
            near = 1e-9 * size
            return float(np.clip(share, by(found - near), by(found + near)))

        yield Answer(
            said + "percentile", reached, share, standard_error=of_all(share)
        )
    k = int(np.searchsorted(below, tail))
    worst = chance[: k + 1].copy()
    worst[k] -= below[k] - tail
    right = float(worst @ worth[: k + 1]) / tail
    short = np.minimum(worth - worth[k], 0.0)
    varies = float(chance @ short**2 - (chance @ short) ** 2)
    yield Answer(
        said + "cvar",
        lambda: ask().cvar,
        right,
        standard_error=math.sqrt(varies / runs) / tail + size / runs / 100,
    )
    centre = float(chance @ worth)
    spread = math.sqrt(chance @ (worth - centre) ** 2)
    yield Answer(
        said + "mean",
        lambda: ask().mean,
        centre,
        standard_error=spread / math.sqrt(runs),
    )
    fourth = float(chance @ (worth - centre) ** 4)
    yield Answer(
        said + "std",
        lambda: ask().std,
        spread,
        standard_error=math.sqrt((fourth - spread**4) / runs) / (2 * spread),
    )


def spread_over(ends, start, end, rate) -> np.ndarray:
    """The time from ``start`` to ``end`` in each period up to ``ends``,
    weighed by ``exp(-rate * t)``."""
    a = np.clip(np.r_[0.0, ends[:-1]], start, end)
    b = np.clip(ends, start, end)
    if not rate:
        return b - a
    return np.exp(-rate * a) * -np.expm1(-rate * (b - a)) / rate


def a_length(rng, time: Stages, past: float = 0.0) -> float:
    """A time drawn, of some length, that has lasted ``past`` already."""
    return lasted(rng, replace(time, at_once=0.0, never=0.0), past)


class Logged:
    """A unit's plan (``Owned``) with a record of it so far, and what it is
    doing at the end of the record."""

    def __init__(self, rng):
        self.unit = unit = Owned(rng, recorded=True, logged=True)
        kept, step, one = unit.kept, unit.step, unit.unit
        self.now = int(rng.integers(max(unit.end // 10, 1), unit.end))
        if kept.done.size and rng.random() < 0.3:
            # On the day a replacement is due, which is then still to come.
            self.now = int(rng.choice(kept.done))
        share, until = float(kept.running[0]), self.now * step
        due = [t * step for t in kept.done if t < self.now]
        at, age, self.outages = 0.0, one.age, []
        while True:
            fails = at + a_length(rng, one.life, age) / share
            stop = next((t for t in due if t >= at), math.inf)
            start = min(fails, stop)
            if start >= until:
                break
            length = one.replaced[1] if stop <= fails else one.repair
            at = start + a_length(rng, length)
            self.outages.append((start, at, stop <= fails))
            age = 0.0
        # What it is doing now, and for how long.
        left = copy.copy(unit)
        first, state = one.age / share, None
        if self.outages:
            start, first, planned = self.outages[-1]
            if first > until:
                time = one.replaced[1] if planned else one.repair
                doing = "task" if planned else "repair"
                state = {
                    (doing, stage): chance
                    for chance, stage in time.begins(until - start)
                }
            first = -first
        self.log = Timeline.from_outages(
            [(a, b if b < until else None) for a, b, _ in self.outages],
            until,
            planned=[planned for *_, planned in self.outages],
        )
        aged = replace(one, age=(until + first) * share if not state else 0.0)
        left.kept = Kept(
            aged,
            kept.running[self.now :],
            kept.done[kept.done >= self.now] - self.now,
            step,
            state=state,
        )
        left.end = unit.end - self.now
        left.prices = {**unit.prices, "acquisition": 0.0}
        last = int(np.searchsorted(unit.turns, self.now, "right")) - 1
        left.turns = np.r_[0, unit.turns[last + 1 :] - self.now]
        left.earns = unit.earns[last:]
        self.left = left

    def spent(self, ends) -> Dict[str, np.ndarray]:
        """What each category has come to in each period, up to the steps
        ``ends``, the last of them now."""
        unit, ends = self.unit, np.asarray(ends) * self.unit.step
        found = {name: np.zeros(ends.size) for name in COMPARED}
        grown = unit.rate - unit.growth
        ups = np.zeros(ends.size)
        for turn, after, earns in zip(
            unit.turns, np.r_[unit.turns[1:], unit.steps], unit.earns
        ):
            span = turn * unit.step, min(after * unit.step, ends[-1])
            if span[0] >= ends[-1]:
                break
            ups += earns * spread_over(ends, *span, unit.rate)
            for a, b, _ in self.outages:
                a, b = max(a, span[0]), min(b, span[1])
                if a < b:
                    ups -= earns * spread_over(ends, a, b, unit.rate)
        found["value"] = ups
        for a, b, planned in self.outages:
            k = int(np.searchsorted(ends, a, "right"))
            paid = math.exp(-grown * a)
            if planned:
                found["preventive"][k] += unit.price * paid
            else:
                found["repair"][k] += unit.prices["repair"] * paid
                found["replace"][k] += unit.prices["replace"] * paid
            b = min(b, ends[-1])
            found["component_downtime"] += unit.prices[
                "downtime"
            ] * spread_over(ends, a, b, grown)
        return found

    def to_come(self, ends) -> Dict[str, np.ndarray]:
        """What each category will come to on average, in each period from
        now up to the steps ``ends``."""
        unit, now = self.unit, self.now * self.unit.step
        found = self.left.flows(np.asarray(ends) - self.now)
        for name in found:
            own = 0.0 if name in ("value", "salvage") else unit.growth
            found[name] = found[name] * math.exp(-(unit.rate - own) * now)
        return found


#: What a record of a unit's times down says of its money.
COMPARED = ("repair", "replace", "preventive", "component_downtime", "value")


@drawn("its record priced, and its states followed from now (kept.Kept)")
def how_a_plan_has_gone(rng):
    """A unit's record so far against what its plan expected, and what the
    plan is worth from the state the unit is in now."""
    it = Logged(rng)
    unit, now = it.unit, it.now
    parts = int(rng.integers(0, 4))
    cut = rng.choice(unit.steps - 1, parts, replace=False) + 1
    ends = np.r_[np.sort(cut), unit.steps].astype(int)
    split = np.unique(np.r_[ends[ends < unit.end], now, unit.end])
    options = unit.options()
    state = options.pop("state")
    ask = functools.cache(
        lambda: unit.plan.plan_vs_actual(
            it.log,
            now * unit.step,
            unit.horizon,
            periods=np.r_[ends[ends < unit.end], unit.end] * unit.step,
            start_state=state and state["unit"],
            **options,
        )
    )
    before, after = split[split <= now], split[split > now]
    plan = unit.flows(split)
    expected = {name: plan[name][: before.size] for name in COMPARED}
    actual, rest = it.spent(before), it.to_come(after)

    def net(flows) -> float:
        return math.fsum(
            float(np.sum(amounts))
            * (1 if name in ("value", "salvage") else -1)
            for name, amounts in flows.items()
        )

    def size(*all_flows) -> float:
        return math.fsum(
            float(np.abs(amounts).sum())
            for flows in all_flows
            for amounts in flows.values()
        )

    bought = unit.prices["acquisition"]
    later = {name: amounts[before.size :] for name, amounts in plan.items()}
    for field, right, parts in (
        ("expected_so_far", net(expected), (expected,)),
        ("actual_so_far", net(actual), (actual,)),
        (
            "variance_so_far",
            net(actual) - net(expected),
            (actual, expected),
        ),
        ("as_planned_so_far", -bought, ({"": bought},)),
        ("plan_npv", net(plan), (plan,)),
        ("plan_rest_npv", net(later), (later,)),
        ("rest_npv", net(rest), (rest,)),
        (
            "change",
            net(actual) - net(expected) + net(rest) - net(later),
            (actual, expected, rest, later),
        ),
    ):
        yield Answer(
            f"UnitPlan.plan_vs_actual {field}",
            functools.partial(lambda field: getattr(ask(), field), field),
            right,
            size=size(*parts),
        )

    def column(table, category, periods):
        found = np.zeros(split.size)
        for row in getattr(ask(), table):
            if row["category"] == category:
                found[row["period"] - 1] += row["present_value"]
        found = found if category in ("value", "salvage") else -found
        return found[periods]

    for table, flows, periods in (
        ("actual_cash_flows", actual, slice(before.size)),
        ("rest_cash_flows", rest, slice(before.size, None)),
    ):
        for category in COMPARED:
            yield Answer(
                f"UnitPlan.plan_vs_actual {table}, {category}",
                functools.partial(column, table, category, periods),
                flows[category],
                size=measured(flows[category]),
            )


def in_time(ask, seconds: float):
    """What ``ask`` gives, unless it takes so long of the processor's time: a
    loop that never ends would keep every check after it waiting."""

    def late(*_):
        raise TimeoutError(f"It had not ended after {seconds:g} s.")

    if not hasattr(signal, "setitimer"):
        return ask()
    before = signal.signal(signal.SIGVTALRM, late)
    signal.setitimer(signal.ITIMER_VIRTUAL, seconds)
    try:
        return ask()
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
        signal.signal(signal.SIGVTALRM, before)


def spread(kept: Kept, ends, count: str) -> np.ndarray:
    """The standard error of the mean of a ``count`` in each period over the
    runs (no less than what one run in all of them may bring)."""
    mean = kept.by_period(ends).get(count)
    if mean is None:  # (It never is any.)
        return np.zeros(ends.size)
    squares, one = kept.squares(ends, count), 1.0
    varies = squares - mean**2
    if count in ("failures", "corrective") and kept.unit.life.at_once:
        # (How many dead ones come first varies, where that takes them as
        # their average: some runs of our own.)
        runs = kept.played(np.random.default_rng(1), PLAYED)
        seen = runs.paid(ends, {"corrective": 1.0}, np.ones_like)
        varies = np.maximum(varies, np.var(seen, axis=1))
    if "downtime" in count:
        # (As long down as a run that is down at all comes to.)
        one = squares / np.maximum(mean, 1e-300)
    return np.sqrt(np.maximum(varies, 0.0) / RUNS + (one / RUNS) ** 2)


def as_data(options: dict) -> dict:
    """A plan's options as a JSON document has them."""
    found = {name: value for name, value in options.items() if value}
    if "state" in found:
        found["state"] = {
            node: {
                field.name: getattr(state, field.name)
                for field in fields(state)
                if getattr(state, field.name) != field.default
            }
            for node, state in found["state"].items()
        }
    earns = found.get("value_rate")
    if isinstance(earns, ValueSchedule):
        found["value_rate"] = {
            "times": list(map(float, earns.times)),
            "rates": list(map(float, earns.rates)),
        }
    return found


@drawn("its states followed a step at a time (kept.Kept)")
def a_plan_asked_for_in_writing(rng):
    """What a plan is worth, how far that may go, how it has gone and how it
    compares with another, asked for and answered as a JSON document."""
    asked = str(
        rng.choice(
            [
                "expected_npv",
                "npv_distribution",
                "plan_vs_actual",
                "compare_npv",
            ]
        )
    )
    now, runs = 0, 300
    if asked == "plan_vs_actual":
        it = Logged(rng)
        unit, now = it.unit, it.now
    else:
        unit = Owned(rng, recorded=asked != "expected_npv", logged=True)
    inputs = {"horizon": unit.horizon, **as_data(unit.options())}
    request = {"schema": 1, "analysis": asked, "inputs": inputs}
    if asked == "plan_vs_actual":
        inputs["timelines"] = {"unit": it.log.to_dict()}
        inputs["now"] = now * unit.step
        if "state" in inputs:
            inputs["start_state"] = inputs.pop("state")
    elif asked != "expected_npv":
        inputs |= {"mc_samples": runs, "seed": 1}
    request["diagram"] = unit.plan.to_dict()
    dearer = float(rng.uniform(1.1, 3))
    if asked == "compare_npv":
        # The same plan, each repair of it dearer.
        prices = replace(
            unit.plan.prices, repair=dearer * unit.prices["repair"]
        )
        request["other"] = replace(unit.plan, prices=prices).to_dict()

    def sent(request) -> dict:
        """The answer to it, both as they are written and read."""
        said = value_plan(json.loads(json.dumps(request)))
        return json.loads(json.dumps(said))

    ask = functools.cache(lambda: sent(request))

    def told(*names):
        found = ask()
        if "refused" in found:
            raise NotImplementedError(found["refused"]["reason"])
        found = found["result"]
        for name in names:
            found = found[name]
        return found

    plan = unit.flows([unit.steps])

    def net(flows) -> tuple:
        """What they come to in all, and by the size of its parts."""
        signs = {"value": 1, "salvage": 1}
        each = [
            signs.get(name, -1) * float(np.sum(amounts))
            for name, amounts in flows.items()
        ]
        return math.fsum(each), math.fsum(map(abs, each))

    worth, size = net(plan)
    said, run = f"value_plan {asked}, ", None
    dearest = max(unit.prices["repair"] + unit.prices["replace"], unit.price)
    if asked == "expected_npv":
        right = {"npv": worth}
    elif asked == "npv_distribution":
        right, run = {"mean": worth}, "samples"
    elif asked == "plan_vs_actual":
        before = unit.flows([now, unit.end])
        gone = {name: before[name][0] for name in COMPARED}
        rest = net({name: amounts[1:] for name, amounts in before.items()})
        spent, left = net(it.spent([now])), net(it.to_come([unit.end]))
        size += spent[1] + left[1]
        right = {
            "plan_npv": worth,
            "change": spent[0] - net(gone)[0] + left[0] - rest[0],
        }
    else:
        right, run = {"mean": plan["repair"][0] * (dearer - 1)}, "differences"
        dearest = unit.prices["repair"] * (dearer - 1)

    def of_runs(_) -> float:
        """The standard error of their mean (one more of the dearest thing
        in them all counted in)."""
        if asked == "compare_npv":
            own = unit.repairs() * (dearer - 1)
        else:
            own = unit.runs()["npv"]
        given = np.std(told(run)) / math.sqrt(runs)
        return as_ours(given, np.std(own) / math.sqrt(runs), dearest / runs)

    @functools.cache
    def again():
        """The answer to the question as the answer gives it back."""
        told()
        return sent(ask()["request"])["result"]

    for field, value in right.items():
        for words, answered in (
            ("", functools.partial(told, field)),
            (", asked again", lambda field=field: again()[field]),
        ):
            yield Answer(
                said + field + words,
                answered,
                value,
                size=None if run else size,
                standard_error=of_runs if run else None,
            )


@drawn("closed form: a Poisson process's mean, and a life known by its log")
def a_service_and_a_fit_asked_for_in_writing(rng):
    """Two questions more, each asked and answered as a JSON document: what a
    service that takes off part of a unit's age is worth, and how sure what
    the unit's failures cost is, its life fitted to so many of them."""

    def sent(analysis: str, plan: UnitPlan, inputs: dict) -> dict:
        request = {
            "schema": 1,
            "analysis": analysis,
            "diagram": plan.to_dict(),
            "inputs": inputs,
        }
        said = value_plan(json.loads(json.dumps(request)))
        return json.loads(json.dumps(said))["result"]

    price, visit = an_amount(rng), an_amount(rng)
    days, every = int(rng.integers(200, 2000)), int(rng.integers(20, 200))
    scale, shape = float(rng.uniform(50, 1000)), float(rng.uniform(1, 5))
    start = date(2027, 1, 4)
    first = int(rng.integers(1, every + 1))
    kept, age = float(rng.uniform(0, 0.9)), float(rng.uniform(0, 500))
    # It is repaired as it was, in no time: its failures are those of its
    # hazard, at the age that each service leaves.
    ends = np.r_[np.arange(first, days, every), days]
    fails, old = 0.0, age
    for span in np.diff(ends, prepend=0):
        fails += ((old + span) / scale) ** shape - (old / scale) ** shape
        old = kept * (old + span)
    alone = ((age + days) / scale) ** shape - (age / scale) ** shape
    visits = visit * (ends.size - 1)
    anchor = (start + timedelta(first)).isoformat()
    task = Task(
        "service", every=Recurrence.every(every, "days", anchor), cost=visit
    )
    unit = UnitPlan(
        surv.Weibull.from_params([scale, shape]),
        "instant",
        imperfect_repair=ImperfectRepair(q=1),
        prices=Prices(repair=price),
    )
    serviced = functools.cache(
        lambda: sent(
            "task_value",
            unit,
            {
                "task": task.to_dict(),
                "usage": {
                    "start": start.isoformat(),
                    "end": (start + timedelta(days)).isoformat(),
                },
                "effect": {
                    "kind": "restoration",
                    "model": "kijima2",
                    "q": kept,
                },
                "unit": "days",
                "age": age,
            },
        )["total"]
    )
    for name, right in {
        "failures_with": fails,
        "failures_without": alone,
        "with_task": price * fails + visits,
        "without_task": price * alone,
        "value": price * (alone - fails) - visits,
    }.items():
        yield Answer(
            f"value_plan task_value, {name}",
            functools.partial(lambda name: serviced()[name], name),
            right,
            size=price * (alone + fails) + visits if name == "value" else None,
        )

    # A rate fitted to ``seen`` failures is known by its log, to one over the
    # root of their number, and what its failures cost goes with it.
    seen, draws = int(rng.integers(5, 200)), 1000
    lives = rng.exponential(scale, seen)
    rate = float(10 ** rng.uniform(-2, 0.5)) / days
    whole = price * -math.expm1(-rate * days) / rate
    plan = UnitPlan(
        surv.Exponential.fit(lives), "instant", prices=Prices(repair=price)
    )
    how_sure = functools.cache(
        lambda: sent(
            "expected_npv_uncertainty",
            plan,
            {
                "horizon": float(days),
                "discount_rate": rate,
                "n_draws": draws,
                "seed": int(seen),
            },
        )
    )
    said = "value_plan expected_npv_uncertainty, "
    likely = -whole / lives.mean()
    yield Answer(said + "nominal", lambda: how_sure()["nominal"], likely)
    for share in (0.1, 0.5, 0.9):
        dearest = likely * math.exp(stats.norm.isf(share) / math.sqrt(seen))
        yield Answer(
            f"{said}share of the draws below",
            functools.partial(
                lambda level: np.mean(np.array(how_sure()["samples"]) < level),
                dearest,
            ),
            share,
            standard_error=math.sqrt(share * (1 - share) / draws),
        )
