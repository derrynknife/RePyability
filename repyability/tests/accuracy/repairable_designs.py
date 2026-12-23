"""What is decided with a repairable system: which of its numbers matter
and how sure its values are, how good its parts must be and how many of
each to fit, how often to test them, and what is done with its runs and its
records.

A slope is a difference of right answers with one number moved a little
either way; a design is right when what it is worth, worked out here, is
that of the best there is; and a range is judged by its own draws, each of
them a system worked out here. The right answers are a unit's renewal
cycle (``One``), a chain's states (``chain.Chain``) or every design tried.
"""

import functools
import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Hashable, Optional, Tuple

import numpy as np

from repyability import (
    BetaFactor,
    CCFGroup,
    PerfectReliability,
    RepairableRBD,
)
from repyability.tests.accuracy.lives import Life, exponential
from repyability.tests.accuracy.lives import a_life as any_life
from repyability.tests.accuracy.money import Priced
from repyability.tests.accuracy.parts import Crewed, Diagram
from repyability.tests.accuracy.repairable import HOW, a_life, a_time
from repyability.tests.accuracy.shared import (
    SHAPES,
    a_component,
    a_mean,
    a_shape,
    steady,
)
from repyability.tests.accuracy.single_parts import hidden, prices
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import System, Unit

SAID = "RepairableRBD."

#: A lever: whose it is, and its name.
Lever = Tuple[Hashable, str]

# ----------------------------------------------------------------------
# A unit by its renewal cycle, and units that are independent
# ----------------------------------------------------------------------


def names_of(life: Life) -> Dict[str, float]:
    """The numbers of a life by the names surpyval has for them."""
    if len(life.modes) > 1:
        return {}
    ((_, kind, first, second),) = life.modes
    if kind == "weibull" and second == 1.0:
        found = {"failure_rate": 1 / first}
    else:
        names = {
            "weibull": ("alpha", "beta"),
            "lognormal": ("mu", "sigma"),
            "gamma": ("alpha", "beta"),
        }[kind]
        found = dict(zip(names, (first, second)))
    if life.dead:
        found["f0"] = life.dead
    if life.never:
        found["lfp_p"] = 1 - life.never
    return found


def with_number(life: Life, name: str, value: float) -> Life:
    """A life with one of its numbers at ``value``."""
    if name == "f0":
        return replace(life, dead=value)
    if name == "lfp_p":
        return replace(life, never=1 - value)
    ((_, kind, first, second),) = life.modes
    if name == "failure_rate":
        first = 1 / value
    elif name in ("alpha", "mu"):
        first = value
    else:
        second = value
    return replace(life, modes=((1.0, kind, first, second),))


@dataclass(frozen=True)
class One:
    """A unit that is new after each repair (in no time with ``repair``
    None), replaced at the age ``every`` if it lasts to it (taking ``off``),
    or if ``tested`` failed unseen until the next of the tests, one each
    ``every``, which it and its repair take no time at."""

    life: Life
    repair: Optional[Life] = None
    every: Optional[float] = None
    off: Optional[Life] = None
    tested: bool = False
    #: What a repair, a planned job (or test) and an hour down cost.
    prices: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def spec(self) -> dict:
        """The unit as RePyability is given it."""

        def length(time):
            return "instant" if time is None else time.model()

        repair, planned, down = self.prices
        found = {
            "reliability": self.life.model(),
            "repairability": length(self.repair),
            "repair_cost": repair,
            "downtime_cost": down,
        }
        if self.tested:
            found["inspection"] = {"interval": self.every, "cost": planned}
        elif self.every:
            found["preventive"] = {
                "interval": self.every,
                "duration": length(self.off),
                "cost": planned,
            }
        return found

    @functools.cached_property
    def rates(self) -> dict:
        """The share of the time it is down, and its failures and its
        planned jobs a unit of time, in the long run."""
        life, every = self.life, self.every
        if self.tested:
            found, _, down = hidden(life, every, 0.0, False)
            return {"down": down, "failures": found, "planned": 1 / every}
        mend = 0.0 if self.repair is None else self.repair.mean
        if every is None:
            if life.never:
                return {"down": 0.0, "failures": 0.0, "planned": 0.0}
            lasts, served = 0.0, (1 - life.dead) * life.mean
        else:
            lasts, served = float(life.lasts(every)), life.time_to(every)
        failed = 1.0 if every is None else float(life.failed(every))
        down = mend * failed + lasts * (self.off.mean if self.off else 0.0)
        cycle = served + down
        return {
            "down": down / cycle,
            "failures": failed / cycle,
            "planned": lasts / cycle,
        }

    @property
    def cost(self) -> float:
        """What it costs a unit of time."""
        kinds = "failures", "planned", "down"
        return sum(p * self.rates[k] for p, k in zip(self.prices, kinds))

    @property
    def levers(self) -> Dict[str, float]:
        """Its numbers, by the names RePyability has for them."""
        found = {}
        times = {
            "reliability": self.life,
            "repairability": self.repair,
            "preventive.duration": self.off,
        }
        for role, time in times.items():
            if time is not None:
                for name, value in names_of(time).items():
                    found[f"{role}.{name}"] = value
        if self.every:
            kind = "inspection" if self.tested else "preventive"
            found[f"{kind}.interval"] = self.every
        return found

    def moved(self, lever: str, value: float) -> "One":
        """The unit with one of its numbers at ``value``."""
        role, _, name = lever.rpartition(".")
        if name == "interval":
            return replace(self, every=value)
        fields = {
            "reliability": "life",
            "repairability": "repair",
            "preventive.duration": "off",
        }
        time = getattr(self, fields[role])
        return replace(self, **{fields[role]: with_number(time, name, value)})


@dataclass
class Plant:
    """Independent units (``One``), at most one of them tested, in a diagram
    of ``edges`` with ``votes``, and what an hour of the system down
    loses."""

    units: Dict[Hashable, One]
    edges: list
    votes: dict = field(default_factory=dict)
    lost: float = 0.0

    def __post_init__(self):
        self.places = System(dict.fromkeys(self.units), self.edges, self.votes)

    def rbd(self) -> RepairableRBD:
        nodes: dict = {name: one.spec() for name, one in self.units.items()}
        nodes |= {vote: PerfectReliability for vote in self.votes}
        return RepairableRBD(
            self.edges, nodes, k=self.votes, downtime_cost_rate=self.lost
        )

    def down(self, q=None, without=None) -> float:
        """The chance that the system is down with each unit down with its
        chance ``q``; with ``without``, that it is down with that unit down
        and not with it up."""
        if q is None:
            q = {name: one.rates["down"] for name, one in self.units.items()}
        others, total = [name for name in q if name != without], 0.0
        for state in itertools.product((True, False), repeat=len(others)):
            up = {name for name, works in zip(others, state) if works}
            if without is None:
                counted = not self.places.works(up)
            else:
                counted = self.places.works(up | {without})
                counted = counted and not self.places.works(up)
            if counted:
                total += math.prod(
                    1 - q[name] if works else q[name]
                    for name, works in zip(others, state)
                )
        return total

    @property
    def cost(self) -> float:
        return sum(o.cost for o in self.units.values()) + self.lost * self.down()

    @property
    def levers(self) -> Dict[Lever, float]:
        return {
            (name, lever): value
            for name, one in self.units.items()
            for lever, value in one.levers.items()
        }

    def moved(self, lever: Lever, value: float) -> "Plant":
        name, own = lever
        units = {**self.units, name: self.units[name].moved(own, value)}
        return Plant(units, self.edges, self.votes, self.lost)


def scale_of(lever: Lever, value: float) -> float:
    """What a lever is moved in proportion to: 1 for the mean of a
    logarithm."""
    return 1.0 if lever[1].endswith(".mu") else abs(value)


def a_length(rng, mean: float) -> Life:
    """How long a job takes, of the mean given, of any kind."""
    kind = str(rng.choice(["exponential", "weibull", "lognormal", "gamma"]))
    if kind == "exponential":
        return exponential(mean)
    return any_life(rng, mean, shares=False)


def a_one(rng, kind: str, mean: float) -> One:
    """A unit of a ``kind``: mended, replaced at an age, or tested."""
    life = any_life(rng, mean)
    planned, unplanned = prices(rng)
    paid = unplanned, planned, unplanned / mean * float(10 ** rng.uniform(-2, 2))
    if kind == "tested":
        life = replace(life, never=0.0)
        every = life.mean * float(10 ** rng.uniform(-2, 0.7))
        return One(life, every=every, tested=True, prices=paid)
    if kind == "mended":
        life = replace(life, never=0.0)
    repair = off = every = None
    if rng.random() < 0.8:
        repair = a_length(rng, mean * float(10 ** rng.uniform(-5, 0)))
    if kind == "replaced":
        every = life.mean * float(10 ** rng.uniform(-1.5, 1))
        if rng.random() < 0.7:
            off = a_length(rng, mean * float(10 ** rng.uniform(-5, -1)))
    return One(life, repair, every, off, prices=paid)


def a_plant(rng, most: int = 3, tested: bool = True) -> Plant:
    """Up to ``most`` units of any lives, mended, replaced at an age, and
    one of them at times tested."""
    names, edges, votes = a_shape(rng, 1, most)
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    kinds = [str(k) for k in rng.choice(["mended", "replaced"], len(names))]
    if tested and rng.random() < 0.4:
        kinds[int(rng.integers(len(names)))] = "tested"
    units = {
        name: a_one(rng, kind, mean * float(10 ** rng.uniform(-0.3, 0.3)))
        for name, kind in zip(names, kinds)
    }
    dearest = max(one.prices[0] for one in units.values())
    lost = dearest / mean * float(10 ** rng.uniform(-1, 3))
    return Plant(units, edges, votes, lost)


# ----------------------------------------------------------------------
# Which numbers matter
# ----------------------------------------------------------------------


def slope(value: Callable, at: float, scale: float, by: float = 1e-5):
    """How fast ``value`` rises at ``at``, times ``scale``."""
    h = by * scale
    return (value(at + h) - value(at - h)) / (2 * by)


def asked_slopes(ask, levers):
    """What ``ask`` gives of the ``levers``, each for a change in proportion
    to it, so the same in any unit."""

    def given():
        found = ask()
        return np.array(
            [
                np.asarray(found[key][name]) * scale_of((key, name), value)
                for (key, name), value in levers.items()
            ]
        )

    return given


@drawn("each unit's renewal cycle, with each number moved either way")
def slopes_of_any_lives(rng):
    """How the availability and the cost rate move in the long run with
    each number of units of any lives, mended, replaced at an age or
    tested."""
    plant = a_plant(rng)
    rbd, levers = plant.rbd(), plant.levers
    if not levers:
        plant = Plant({"a": One(exponential(100.0), exponential(1.0))}, SHAPES["one"][1])
        rbd, levers = plant.rbd(), plant.levers
    asked = functools.cache(
        lambda: rbd.parameter_sensitivity(of=("availability", "cost_rate"))
    )
    up, cost, ups, costs = [], [], [], []
    for (name, own), value in levers.items():
        one, scale = plant.units[name], scale_of((name, own), value)
        matters = plant.down(without=name)

        def of(kind):
            return slope(
                lambda v: getattr(one.moved(own, v), "cost")
                if kind == "cost"
                else one.moved(own, v).rates["down"],
                value,
                scale,
            )

        change = matters * of("down")
        up.append(-change)
        # One near nothing is what is left of two that cancel.
        ups.append(max(abs(change), 0.01 * matters * one.rates["down"]))
        cost.append(of("cost") + plant.lost * change)
        costs.append(
            max(abs(cost[-1]), 0.01 * (one.cost + plant.lost * ups[-1]))
        )
    for of, right, size in (
        ("availability", up, ups),
        ("cost_rate", cost, costs),
    ):
        for lever, value, right_, size_ in zip(levers, levers.values(), right, size):
            yield Answer(
                f"{SAID}parameter_sensitivity {of}",
                asked_slopes(lambda of=of: asked()[of], {lever: value}),
                [right_],
                [size_],
            )


@drawn("each unit's renewal cycle, with each number at its low and high")
def ranges_of_any_lives(rng):
    """The availability and the cost rate in the long run with each number
    of units of any lives at its low and its high."""
    plant = a_plant(rng)
    rbd, own = plant.rbd(), functools.cache(plant.moved)
    quantity = str(rng.choice(["availability", "cost_rate"]))
    relative = float(rng.uniform(0.02, 0.5))
    found = rbd.tornado(quantity=quantity, relative=relative)
    yield from ends_of(found, quantity, own)


#: What is asked for: the long run, the mean over a window, or a time.
WHEN = (None, "window", "x")


def ends_of(found, quantity, moved, down=None, cost=None):
    """A tornado's rows beside what each system it moves to is worth."""
    down = down or (lambda plant: plant.down())
    cost = cost or (lambda plant: plant.cost)
    for row in found.rows:
        at = [moved((row.key, row.name), v) for v in (row.low, row.high)]
        given = row.value_low, row.value_high
        if quantity == "availability":
            off = [down(plant) for plant in at]
            right, size = [1 - q for q in off], sum(off)
        else:
            right = [cost(plant) for plant in at]
            size = sum(right)
        yield Answer(f"{SAID}tornado {quantity}", given, right)
        yield Answer(
            f"{SAID}tornado {quantity} swing",
            row.swing,
            abs(right[1] - right[0]),
            size,
        )


# ----------------------------------------------------------------------
# Units followed from state to state, with their numbers moved
# ----------------------------------------------------------------------


def stage_numbers(time) -> Dict[str, float]:
    """The numbers of a time of stages that it can be followed with moved:
    all but how many stages it has."""
    if time is None or len(time.routes) > 1:
        return {}
    ((_, k, rate),) = time.routes
    found = {"failure_rate" if k == 1 else "beta": rate}
    if time.at_once:
        found["f0"] = time.at_once
    if time.never:
        found["lfp_p"] = 1 - time.never
    return found


def stage_moved(time, name: str, value: float):
    if name == "f0":
        return replace(time, at_once=value)
    if name == "lfp_p":
        return replace(time, never=1 - value)
    ((share, k, _),) = time.routes
    return replace(time, routes=((share, k, value),))


@dataclass
class Tended:
    """A system of units followed from state to state, at most one of them
    with work set on the clock, and what it costs."""

    priced: Priced

    @property
    def levers(self) -> Dict[Lever, float]:
        found: Dict[Lever, float] = {}
        system = self.priced.system
        for name, unit in system.units.items():
            for role, time in self.times(unit).items():
                for number, value in stage_numbers(time).items():
                    found[name, f"{role}.{number}"] = value
            if unit.replaced:
                found[name, "preventive.interval"] = (
                    unit.replaced[0] * system.step
                )
            if unit.tested:
                every, _, _, seen, _ = unit.tested
                found[name, "inspection.interval"] = every * system.step
                if seen < 1:
                    found[name, "inspection.coverage"] = seen
        return found

    @staticmethod
    def times(unit: Unit) -> dict:
        """The lengths of a unit's times, by the names of what they are."""
        return {
            "reliability": unit.life,
            "repairability": unit.repair,
            "preventive.duration": unit.replaced and unit.replaced[1],
            "inspection.duration": unit.tested and unit.tested[2],
        }

    def moved(self, lever: Lever, value: float) -> "Tended":
        """The same with one number at ``value``. (An interval is so many
        steps of the clock, and is moved by the length of the step.)"""
        system, (name, own) = self.priced.system, lever
        unit, (role, _, number) = system.units[name], own.rpartition(".")
        if number == "interval":
            each = (unit.replaced or unit.tested)[0]
            system = replace(system, step=value / each)
            return Tended(replace(self.priced, system=system))
        if number == "coverage":
            tests = (*unit.tested[:3], value, unit.tested[4])
            unit = replace(unit, tested=tests)
        else:
            time = stage_moved(self.times(unit)[role], number, value)
            if role == "reliability":
                unit = replace(unit, life=time)
            elif role == "repairability":
                unit = replace(unit, repair=time)
            elif role == "preventive.duration":
                unit = replace(unit, replaced=(unit.replaced[0], time))
            else:
                tests = (*unit.tested[:2], time, *unit.tested[3:])
                unit = replace(unit, tested=tests)
        units = {**system.units, name: unit}
        system = replace(system, units=units, _known={})
        return Tended(replace(self.priced, system=system))

    def rates(self, when=None, steps=0) -> Tuple[float, float]:
        """The share of the time it is down and what it costs a unit of
        time: in the long run, over a ``"window"`` of so many steps from
        new, or how likely it is to be down at that time (``"x"``)."""
        system = self.priced.system
        chain, period = system.chain(), system.period
        if when is None:
            ever = chain.long_run(
                system.step, period, system.schedule(period or 0)
            )

            def count(name):
                return ever.get(name, 0.0)

        else:
            at = chain.follow([0, steps], system.step, system.schedule(steps))
            if when == "x":
                down = at.probability(lambda s: not system.working(s))
                return float(down[-1]), math.nan

            def count(name):
                return float(at.count(name)[-1]) / (steps * system.step)

        bill = self.priced.bill(lambda *_: count)
        return count("downtime"), math.fsum(bill.values())


def a_tended(rng) -> Tended:
    """One or two units with lives and repairs of any stages, one of them
    at times replaced on dates or tested."""
    names, edges, votes = a_shape(rng, 1, 2)
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    step, units, paid = mean / 64, {}, {}
    set_ = names[int(rng.integers(len(names)))] if rng.random() < 0.7 else None
    for name in names:
        own = mean * float(10 ** rng.uniform(-0.3, 0.3))
        life = a_life(rng, own, 3 if len(names) < 2 else 2, one=True)
        repair = a_time(rng, own * float(10 ** rng.uniform(-4, -0.5)), 2, True)
        unit = Unit(life, repair)
        if name == set_:
            every = int(rng.integers(4, 129))
            off = None
            if rng.random() < 0.7:
                short = every * step * float(10 ** rng.uniform(-3, -1.5))
                off = a_time(rng, short, 2, one=True)
            if rng.random() < 0.5:
                # (What is dead on arrival is refused with dates.)
                life = replace(life, at_once=0.0)
                unit = Unit(life, repair, replaced=(every, off))
            else:
                # (What is dead on arrival or never fails is refused with
                # tests that take time or miss.)
                life = replace(life, at_once=0.0, never=0.0)
                seen, full = 1.0, 1
                if rng.random() < 0.4:
                    seen, full = float(rng.uniform(0.5, 0.99)), 3
                tested = (every, every, off, seen, full)
                quick = replace(repair, routes=((1.0, 1, 20 / every / step),))
                mends = quick if rng.random() < 0.6 else None
                unit = Unit(life, mends, tested=tested)
        units[name] = unit
        planned, unplanned = prices(rng)
        paid[name] = {
            "repair_cost": unplanned,
            "replace_cost": 0.0,
            "preventive": planned,
            "inspection": planned,
            "acquisition_cost": 0.0,
            "downtime_cost": unplanned / mean,
        }
    lost = unplanned / mean * float(10 ** rng.uniform(-1, 3))
    return Tended(Priced(System(units, edges, votes, step), paid, lost))


@drawn(HOW + ", with each number moved either way")
def slopes_from_state_to_state(rng):
    """How the availability and the cost rate move with each number of a
    system one unit of which may be replaced on dates or tested: in the
    long run, over a window and at a time from new."""
    tended = a_tended(rng)
    rbd, step = tended.priced.rbd(), tended.priced.system.step
    for when in WHEN:
        steps, levers = int(rng.integers(2, 256)), tended.levers
        of, given = str(rng.choice(["availability", "cost_rate"])), {}
        if when:
            # The clock's steps would not reach the time with an interval
            # moved; and of the others two are enough.
            levers = {k: v for k, v in levers.items() if "interval" not in k[1]}
            some = rng.choice(len(levers), min(2, len(levers)), replace=False)
            levers = dict(list(levers.items())[i] for i in some)
            of = "availability" if when == "x" else of
            given = {when: steps * step}
        asked = functools.cache(
            lambda given=given, of=of, levers=levers: rbd.parameter_sensitivity(
                of=of, unit_costs=dict.fromkeys(levers, 1.0), **given
            )
        )
        which = int(of == "cost_rate")
        base = tended.rates(when, steps)[which]
        for lever, value in levers.items():
            scale, h = scale_of(lever, value), 1e-4
            if lever[1].endswith(("lfp_p", "coverage")):
                h = min(h, (1 - value) / value / 2)
            low, high = (
                tended.moved(lever, value + by * scale).rates(when, steps)
                for by in (-h, h)
            )
            right = (high[which] - low[which]) / (2 * h)
            right = right if which else -right
            yield Answer(
                f"{SAID}parameter_sensitivity {of} {when or ''}".rstrip(),
                asked_slopes(asked, {lever: value}),
                [right],
                [max(abs(right), 0.01 * base)],
            )


@drawn(HOW + ", with each number at its low and high")
def ranges_from_state_to_state(rng):
    """The same with each number at its low and its high."""
    tended = a_tended(rng)
    rbd, steps = tended.priced.rbd(), int(rng.integers(2, 256))
    system = tended.priced.system
    for when in (None, WHEN[rng.integers(1, 3)]):
        given = {when: steps * system.step} if when else {}
        quantity = "availability"
        if when != "x" and rng.random() < 0.5:
            quantity = "cost_rate"
        found = rbd.tornado(quantity=quantity, relative=0.2, **given)
        rows = [
            row
            for row in found.rows
            if (row.key, row.name) in tended.levers
            and not (when and row.name.endswith("interval"))
        ]
        yield from ends_of(
            replace(found, rows=rows),
            quantity,
            tended.moved,
            lambda each, when=when: each.rates(when, steps)[0],
            lambda each, when=when: each.rates(when, steps)[1],
        )


class Sharing:
    """Units of constant rates that share a number of repair crews, or some
    of which a common cause can fail together, or both."""

    def __init__(self, rng):
        names, self.edges, self.votes = a_shape(rng, 2, 4)
        kind = str(rng.choice(["crews", "cause", "both"]))
        self.names, self.members = tuple(names), ()
        self.levers: Dict[Lever, float] = {}
        rates = {name: 1 / a_mean(rng) for name in names}
        repairs = {
            name: rate / 10 ** rng.uniform(-3, 0)
            for name, rate in rates.items()
        }
        if kind != "crews":
            most = int(rng.integers(2, len(names) + 1))
            self.members = one = tuple(names[:most])
            self.levers[one, "reliability.failure_rate"] = rates[names[0]]
            self.levers[one, "repairability.failure_rate"] = repairs[names[0]]
            beta = float(10 ** rng.uniform(-2, -0.3))
            self.levers[one, "ccf_beta"] = beta
        for name in names[len(self.members) :]:
            self.levers[name, "reliability.failure_rate"] = rates[name]
            self.levers[name, "repairability.failure_rate"] = repairs[name]
        if kind != "cause":
            crews = int(rng.integers(1, len(names)))
            self.levers[None, "repair_crews"] = crews

    def diagram(self, moved: Dict[Lever, float] = {}) -> Diagram:
        """The diagram with some of its levers moved."""
        at = {**self.levers, **moved}
        beta = at.get((self.members, "ccf_beta"), 0.0)
        rates, repairs, causes = {}, {}, []
        for name in self.names:
            key = self.members if name in self.members else name
            rates[name] = at[key, "reliability.failure_rate"]
            repairs[name] = at[key, "repairability.failure_rate"]
            own = 1 - beta if name in self.members else 1.0
            causes.append((own * rates[name], (name,)))
        options: dict = {}
        if self.members:
            shared = beta * rates[self.members[0]]
            causes.append((shared, self.members))
            group = CCFGroup(list(self.members), BetaFactor(beta))
            options["ccf_groups"] = [group]
        crews = at.get((None, "repair_crews"))
        if crews:
            options["repair_crews"] = int(crews)
        units = Crewed(self.names, tuple(causes), repairs, crews, rates=rates)
        return Diagram([units], self.edges, self.votes, 1.0, options)

    def down(self, moved={}, when=None, steps=0) -> float:
        diagram = self.diagram(moved)
        chain = diagram.chain()
        if when is None:
            return chain.long_run().get("downtime", 0.0)
        at = chain.follow([steps])
        if when == "window":
            return float(at.count("downtime")[0]) / steps
        return float(at.probability(lambda s: not diagram.working(s))[0])


@drawn(HOW + ", with each number moved either way")
def slopes_of_units_together(rng):
    """How the availability moves with each number of units that share
    repair crews or a common cause, and with one more crew."""
    sharing = Sharing(rng)
    rbd = sharing.diagram().rbd()
    steps = int(10 ** rng.uniform(1, 4.3))
    for when in WHEN:
        given = {when: float(steps)} if when else {}
        asked = functools.cache(
            lambda given=given: rbd.parameter_sensitivity(**given)
        )
        base = sharing.down({}, when, steps)
        for lever, value in sharing.levers.items():
            if lever[1] == "repair_crews":
                right = base - sharing.down({lever: value + 1}, when, steps)
                right *= value
                size = value * base
            else:
                h = 1e-4
                low, high = (
                    sharing.down({lever: value * (1 + by)}, when, steps)
                    for by in (-h, h)
                )
                right = (low - high) / (2 * h)
                size = max(abs(right), 0.01 * base)
            yield Answer(
                f"{SAID}parameter_sensitivity {lever[1]} {when or ''}".rstrip(),
                asked_slopes(asked, {lever: value}),
                [right],
                [size],
            )


@drawn(HOW + ", with each number at its low and high")
def ranges_of_units_together(rng):
    """The same with each number at its low and its high."""
    sharing = Sharing(rng)
    rbd = sharing.diagram().rbd()
    steps = int(10 ** rng.uniform(1, 4.3))
    when = WHEN[rng.integers(3)]
    found = rbd.tornado(**({when: float(steps)} if when else {}))
    yield from ends_of(
        found,
        "availability",
        lambda lever, value: {lever: value},
        lambda moved: sharing.down(moved, when, steps),
    )
