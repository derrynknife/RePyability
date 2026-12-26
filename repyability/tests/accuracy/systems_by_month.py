"""A system on the calendar: how often it and its parts fail in each month
(or week, or quarter) of a forecast, how long they are down, what is mended,
replaced and tested, and what that costs then and is worth today.

Its time is real time, so a part that runs a share of it lives so much
longer; its states are followed a quarter of an hour at a time
(``chain.Chain``) to the end of each period, as the walk of the site's
calendar has it (``on_site``).
"""

import functools
import math
from dataclasses import replace

import numpy as np

from repyability import RepairableRBD
from repyability.schedule import (
    CalendarContext,
    UsageForecast,
    events_by_period,
)
from repyability.tests.accuracy.calendar import YEAR, Plant, a_year, of_money
from repyability.tests.accuracy.chain import Followed
from repyability.tests.accuracy.forecasts import Asked
from repyability.tests.accuracy.lives import few_digits
from repyability.tests.accuracy.money import Priced, an_amount, worth
from repyability.tests.accuracy.on_site import DAY, said
from repyability.tests.accuracy.repairable import SHAPES, a_life, a_time
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Stages, System, Unit
from repyability.tests.accuracy.unit_plans import in_range, measured

#: A quarter of an hour on each clock.
CLOCKS = {"hours": 0.25, "days": 1 / DAY, "weeks": 1 / (7 * DAY)}


def slower(life: Stages, share: float) -> Stages:
    """A life in running time, as one that runs ``share`` of the time has it
    on the calendar."""
    routes = tuple((one, k, rate * share) for one, k, rate in life.routes)
    return replace(life, routes=routes)


class OnACalendar:
    """A priced system of up to three units on a site's calendar, as it is
    given (``given``) and as it lives in real time (``lived``), and the
    share of the time that each of its units runs."""

    def __init__(self, rng):
        self.plant = plant = Plant(rng, days=(20, 350))
        # (In days and weeks what is due on one date is added up to it by
        # sums that need not end in the same last digit.)
        self.clock = str(rng.choice(list(CLOCKS)))
        self.step = step = CLOCKS[self.clock]
        self.steps = steps = plant.end - plant.begin
        self.asked = Asked(rng, plant)
        self.ends = self.asked.ends - plant.begin
        fits = [name for name, shape in SHAPES.items() if len(shape[0]) < 4]
        names, edges, votes = SHAPES[str(rng.choice(fits))]
        mean = steps * step / float(np.exp(rng.uniform(*np.log([0.1, 10]))))
        every = int(steps * np.exp(rng.uniform(*np.log([1 / 40, 1 / 2]))))
        units, prices, self.shares = {}, {}, {}
        #: The time between two tasks of each unit that has them, in its
        #: mean lives.
        self.apart = []
        for name in names:
            own = mean * float(10 ** rng.uniform(-0.3, 0.3))
            kind = str(rng.choice(["mended", "on dates", "tested"]))
            share = 1.0
            if rng.random() < 0.4:
                share = self.shares[name] = few_digits(rng.uniform(0.1, 0.95))
            # (A mixture on a duty, or replaced on dates, is refused, and so
            # is one that may be dead on arrival and is replaced on them.)
            one = share < 1 or kind == "on dates" or len(names) > 2
            most = 3 if len(names) > 2 else 4
            life = a_life(rng, own * share, most=most, one=one)
            short = own * float(10 ** rng.uniform(-4, -0.5))
            repair, own_every = None, every * int(rng.integers(1, 4))
            if kind != "tested" and rng.random() < 0.8:
                repair = a_time(rng, short, most=2, one=True)
            replaced = tested = off = None
            if kind == "on dates":
                life = replace(life, at_once=0.0)
                if rng.random() < 0.6:
                    off = a_time(rng, short / 2, most=2, one=True)
                replaced = own_every, off
                self.apart.append(own_every * step / own)
            elif kind == "tested":
                # (One that may never fail is simulated where it is tested.)
                life = replace(life, never=0.0)
                tested = own_every, own_every, None, 1.0, 1
                self.apart.append(own_every * step / own)
            age = 0.0
            if rng.random() < 0.3:
                age = own * share * float(rng.uniform(0, 1.5))
            units[name] = Unit(life, repair, replaced, tested=tested, age=age)
            prices[name] = {
                price: an_amount(rng)
                for price in (
                    "repair_cost",
                    "replace_cost",
                    "preventive",
                    "inspection",
                    "acquisition_cost",
                )
            }
            prices[name]["downtime_cost"] = an_amount(rng) / mean
        lost = 10 * an_amount(rng) / mean
        self.given = Priced(System(units, edges, votes, step), prices, lost)
        lived = {}
        for name, unit in units.items():
            share = self.shares.get(name, 1.0)
            life, age = slower(unit.life, share), unit.age / share
            lived[name] = replace(unit, life=life, age=age)
        system = System(lived, edges, votes, step)
        self.lived = Priced(system, prices, lost)

    def followed(self, rate: float = 0.0):
        """Its chain at the end of each period, what it counts being weighed
        at ``rate`` (a unit of the clock)."""
        system = self.lived.system
        chain = worth(system.chain(), rate)
        ends = [0, *self.ends.tolist()]
        return chain.follow(ends, self.step, system.schedule(self.steps))

    def context(self) -> CalendarContext:
        plant = self.plant
        frame = UsageForecast.calendar(
            said(*plant.start), said(*plant.stop), time_zone=plant.site.zone
        )
        return CalendarContext(frame, self.shares, unit=self.clock)


def each(followed: Followed, *name) -> np.ndarray:
    """What is counted in each period, of a chain followed from 0 to the ends
    of them all (what comes at 0 is in the first)."""
    count = followed.count(name if len(name) > 1 else name[0])
    return np.diff(count[1:], prepend=0.0)


@problem("every state followed to the end of each month (chain.Chain)")
def work_due_on_one_date():
    """How often a plant of three units that needs two goes down in each
    month, where work on one falls due with every second test of another and
    work on the third with every third, on a clock in hours, days or weeks:
    the dates are the same, though they need not add up to the same last
    digit."""
    names, edges, votes = SHAPES["two of three"]
    frame = UsageForecast.calendar("2027-01-01", "2027-07-01")
    ends = (np.cumsum([31, 28, 31, 30, 31, 30]) * DAY).tolist()
    every = 218  # 54.5 h
    for clock, step in CLOCKS.items():
        hour = 4 * step
        off = Stages(((1.0, 2, 2 / (8 * hour)),))
        replaced = Unit(Stages(((1.0, 1, 1 / (5000 * hour)),)), off)
        units = {
            "a": replace(replaced, replaced=(3 * every, off)),
            "b": Unit(
                Stages(((1.0, 1, 1 / (200 * hour)),)),
                tested=(every, every, None, 1.0, 1),
            ),
            "c": replace(replaced, replaced=(2 * every, off)),
        }
        system = System(units, edges, votes, step)
        schedule = system.schedule(ends[-1])
        followed = system.chain().follow([0, *ends], step, schedule)
        ask = functools.partial(
            events_by_period,
            system.rbd(),
            CalendarContext(frame, unit=clock),
            "month",
        )
        for field, count in (
            ("system_planned_outages", "planned outages"),
            ("system_failures", "failures"),
        ):
            yield Answer(
                f"events_by_period of work on one date, {field}, in {clock}",
                lambda ask=ask, field=field: getattr(ask().events, field),
                each(followed, count),
            )


@drawn("the dates of the inspections, all of which are carried out")
def inspections_counted_in_the_histories(rng):
    """A unit inspected every so many days, and replaced then past an age,
    mended in no time so that it is there for each inspection, beside one
    whose repairs leave it older than new, so that the months are counted in
    simulations: how many inspections there are in each, whether they replace
    the unit or not, and what they are all worth today."""
    mean = float(10 ** rng.uniform(1.8, 2.8))
    every = float(rng.integers(5, 41))
    price = an_amount(rng)
    kept = Unit(a_life(rng, mean, 3, one=True)).spec(1.0)
    kept["preventive"] = {
        "policy": "condition",
        "interval": every,
        "threshold": float(rng.uniform(0.01, 0.4)),
        "inspection_cost": price,
        "duration": float(rng.choice([0.0, rng.uniform(0.1, 2.0)])),
    }
    other = Unit(a_time(rng, 100.0), a_time(rng, 3.0)).spec(1.0)
    other["repair"] = {"model": "kijima1", "q": float(rng.uniform(0.1, 0.9))}
    edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    rbd = RepairableRBD(edges, {"a": kept, "b": other})
    discount = float(rng.uniform(0.0, 0.2))
    ask = functools.cache(
        lambda: events_by_period(
            rbd,
            UsageForecast.calendar("2027-01-01", "2028-01-01"),
            "month",
            unit="days",
            cost=True,
            discount=discount,
            mc_samples=50,
            seed=int(1e6 * mean),
        )
    )
    dates = every * np.arange(1, math.ceil(365 / every))
    days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    right = np.diff(np.searchsorted(dates, np.cumsum(days)), prepend=0)
    said = "events_by_period counted in histories, "
    yield Answer(
        said + "node_inspections",
        lambda: ask().events.node_inspections["a"],
        right.astype(float),
    )
    yield Answer(
        said + "npv",
        lambda: ask().npv,
        price * np.sum((1 + discount) ** (-dates / YEAR)),
    )


@drawn("every state followed to the end of each period (chain.Chain)")
def what_a_system_does_each_month(rng):
    """How often a system and its parts fail in each month, or week, or
    quarter, how long they are down, what is done to them, and what that
    costs and is worth today."""
    system = in_range(OnACalendar, rng)
    discount, rises, net = of_money(rng)
    rate = math.log1p(net) / (YEAR * DAY * system.step)
    now, later = system.followed(), system.followed(rate)

    # (The ages are those of real time: NodeState's, for a share of the time.)
    ask = functools.cache(
        lambda: events_by_period(
            system.given.rbd(),
            system.context(),
            system.asked.period,
            year_start=system.asked.year_start,
            state=system.lived.system.state,
            cost=True,
            mc_samples=20,
            seed=1,
            discount=discount,
            escalation=rises,
        )
    )

    def event(field, name=None):
        found = getattr(ask().events, field)
        return found if name is None else found[name]

    said = "events_by_period of a system, "
    for field, count in (
        ("system_failures", "failures"),
        ("system_planned_outages", "planned outages"),
        ("system_downtime", "downtime"),
        ("system_planned_downtime", "planned downtime"),
    ):
        right = each(now, count)
        size = measured(right)
        if count == "planned downtime":
            # (Worked out as all of it less what is not planned.)
            size = np.maximum(size, 1e-6 * each(now, "downtime").sum())
        yield Answer(
            said + field, functools.partial(event, field), right, size=size
        )
    for name in system.given.system.units:
        for count in (
            "failures",
            "corrective",
            "preventive",
            "inspections",
            "downtime",
        ):
            right = each(now, name, count)
            yield Answer(
                f"{said}node_{count}",
                functools.partial(event, f"node_{count}", name),
                right,
                size=measured(right),
            )

    def bill(followed) -> np.ndarray:
        found = system.lived.bill(
            lambda *_: lambda count: (
                each(followed, *count)
                if isinstance(count, tuple)
                else each(followed, count)
            )
        )
        return sum(found.values())

    cost, npv = bill(now), bill(later)
    years = system.steps / (DAY * YEAR)
    yield Answer(
        said + "cost", lambda: ask().cost.mean, cost, size=measured(cost)
    )
    yield Answer(
        said + "expected_npv",
        lambda: ask().expected_npv,
        npv,
        size=measured(npv),
    )
    yield Answer(said + "npv", lambda: ask().npv, npv.sum())
    yield Answer(
        said + "eac", lambda: ask().eac, a_year(npv.sum(), net, years)
    )
