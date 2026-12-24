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
import surpyval as surv
from scipy import linalg, optimize, special, stats

from repyability import (
    BetaFactor,
    CCFGroup,
    PerfectReliability,
    RepairableRBD,
    Timeline,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.lives import (
    Life,
)
from repyability.tests.accuracy.lives import a_life as any_life
from repyability.tests.accuracy.lives import exponential, few_digits, halved
from repyability.tests.accuracy.missions_ranges import on_record
from repyability.tests.accuracy.money import (
    Priced,
    Run,
    a_way_of_running,
    an_amount,
    worth,
)
from repyability.tests.accuracy.parts import Alone, Crewed, Diagram
from repyability.tests.accuracy.repairable import (
    HOW,
    a_life,
    a_time,
    drawn_times,
)
from repyability.tests.accuracy.shared import (
    SHAPES,
    a_component,
    a_mean,
    a_plain_unit,
    a_shape,
    crewed,
    estimated,
    steady,
    with_common_causes,
)
from repyability.tests.accuracy.single_parts import a_rate, hidden, prices
from repyability.tests.accuracy.standard import (
    Answer,
    drawn,
    often,
    problem,
)
from repyability.tests.accuracy.system_results import (
    importances,
    of_independent_units,
)
from repyability.tests.accuracy.systems import System, Unit
from repyability.tests.accuracy.unrepaired import slopes_beside

SAID = "RepairableRBD."

#: A lever: whose it is, and its name.
Lever = Tuple[Hashable, str]
FAILS, MENDED = "reliability.failure_rate", "repairability.failure_rate"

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
        return (
            sum(o.cost for o in self.units.values()) + self.lost * self.down()
        )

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
    paid = (
        unplanned,
        planned,
        unplanned / mean * float(10 ** rng.uniform(-2, 2)),
    )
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


@problem("closed form: up m / (l + m) of the time")
def slopes_of_a_pump_and_its_spare():
    """Two pumps of constant rates, one enough: the slopes of the time that
    both are down, and of what they cost, by hand; and both with a tenth
    more or less on each rate."""
    fails, mended = 1 / 1000, 1 / 10
    paid, lost = 500.0, 1000.0
    pump = a_component(fails, mended, repair_cost=paid)
    rbd = RepairableRBD(
        SHAPES["parallel"][1], {"a": pump, "b": pump}, downtime_cost_rate=lost
    )
    both = fails + mended
    q = fails / both
    # Of the one pump: d q / d l and d q / d m; it is mended l (1 - q).
    by_fails, by_mended = mended / both**2, -fails / both**2
    right = {
        "availability": [-q * by_fails, -q * by_mended],
        "cost_rate": [
            lost * q * by_fails + paid * (1 - q - fails * by_fails),
            lost * q * by_mended - paid * fails * by_mended,
        ],
    }
    spent = lost * q**2 + 2 * paid * fails * (1 - q)
    values = {"availability": q**2, "cost_rate": spent}
    for of, slopes in right.items():
        slopes = np.array(slopes) * [fails, mended]  # in proportion
        yield Answer(
            f"{SAID}parameter_sensitivity {of}",
            lambda of=of: np.array(
                list(rbd.parameter_sensitivity(of=of)["a"].values())
            )
            * [fails, mended],
            slopes,
            size=slopes_beside(slopes, values[of]),
        )

    def worth_at(fails, mended):
        return 1 - q * fails / (fails + mended)

    found = functools.cache(rbd.tornado)
    for name, by_low, by_high in (
        (FAILS, worth_at(0.9 * fails, mended), worth_at(1.1 * fails, mended)),
        (MENDED, worth_at(fails, 0.9 * mended), worth_at(fails, 1.1 * mended)),
    ):

        def row(name=name):
            return next(r for r in found().rows if r.name == name)

        yield Answer(
            f"{SAID}tornado availability",
            lambda row=row: [row().value_low, row().value_high],
            [by_low, by_high],
        )
        yield Answer(
            f"{SAID}tornado availability swing",
            lambda row=row: row().swing,
            abs(by_high - by_low),
        )


@drawn("each unit's renewal cycle, with each number moved either way")
def slopes_of_any_lives(rng):
    """How the availability and the cost rate move in the long run with
    each number of units of any lives, mended, replaced at an age or
    tested."""
    plant = a_plant(rng)
    rbd, levers = plant.rbd(), plant.levers
    if not levers:
        plant = Plant(
            {"a": One(exponential(100.0), exponential(1.0), prices=(1, 0, 0))},
            SHAPES["one"][1],
        )
        rbd, levers = plant.rbd(), plant.levers
    asked = functools.cache(
        lambda: rbd.parameter_sensitivity(of=("availability", "cost_rate"))
    )
    up, cost = [], []
    for (name, own), value in levers.items():
        one, scale = plant.units[name], scale_of((name, own), value)
        matters = plant.down(without=name)

        def of(kind):
            return slope(
                lambda v: (
                    getattr(one.moved(own, v), "cost")
                    if kind == "cost"
                    else one.moved(own, v).rates["down"]
                ),
                value,
                scale,
            )

        change = matters * of("down")
        up.append(-change)
        cost.append(of("cost") + plant.lost * change)
    for of, right, value_ in (
        ("availability", up, plant.down()),
        ("cost_rate", cost, plant.cost),
    ):
        size = slopes_beside(right, value_)
        for lever, value, right_, size_ in zip(
            levers, levers.values(), right, size
        ):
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
    try:
        found = rbd.tornado(quantity=quantity, relative=relative)
    except NotImplementedError as why:  # one of the lives it moves to
        refused = why

        def given():
            raise refused

        yield Answer(f"{SAID}tornado {quantity}", given, math.nan)
        return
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
            # (What is left of 1 has the rounding of 1.)
            each = np.maximum(right, 1e-6)
        else:
            right = each = [cost(plant) for plant in at]
            size = sum(right)
        yield Answer(f"{SAID}tornado {quantity}", given, right, each)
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
    # (Exact in binary, so that a time on a date is on it.)
    step, units, paid = few_digits(mean / 64), {}, {}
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
            levers = {
                k: v for k, v in levers.items() if "interval" not in k[1]
            }
            some = rng.choice(len(levers), min(2, len(levers)), replace=False)
            levers = dict(list(levers.items())[i] for i in some)
            of = "availability" if when == "x" else of
            given = {when: steps * step}
        more = given | {"unit_costs": dict.fromkeys(levers, 1.0)}
        asked = functools.cache(
            lambda more=more, of=of: rbd.parameter_sensitivity(of=of, **more)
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
                slopes_beside([right], base),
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
                size = slopes_beside(right, base)
            said = f"{SAID}parameter_sensitivity {lever[1]}"
            yield Answer(
                f"{said} {when}" if when else said,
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


# ----------------------------------------------------------------------
# How sure the values are
# ----------------------------------------------------------------------

GAUSS = np.polynomial.legendre.leggauss(12)


@dataclass
class Rates:
    """Independent units of constant rates, ``(fails, mended)`` each, what a
    repair and an hour down of each cost, and what an hour of the system
    down loses and up earns: its values in closed form (over time, sums of
    exponentials added up by Gauss's rule), at rates that may be arrays of
    one shape."""

    rates: Dict[Hashable, Tuple[Any, Any]]
    prices: Dict[Hashable, Tuple[float, float]]
    edges: list
    votes: dict
    lost: float
    earned: float = 0.0
    discount: float = 0.0
    #: Those in a repair at 0.
    failed: Tuple[Hashable, ...] = ()

    def __post_init__(self):
        self.plant = Plant(dict.fromkeys(self.rates), self.edges, self.votes)

    def rbd(self) -> RepairableRBD:
        nodes: dict = {
            name: a_component(
                *rates,
                repair_cost=self.prices[name][0],
                downtime_cost=self.prices[name][1],
            )
            for name, rates in self.rates.items()
        }
        nodes |= {vote: PerfectReliability for vote in self.votes}
        return RepairableRBD(
            self.edges, nodes, k=self.votes, downtime_cost_rate=self.lost
        )

    def at(self, moved: Dict[Lever, Any]) -> "Rates":
        """The same with some rates at other values."""
        rates = {}
        for name, (fails, mended) in self.rates.items():
            rates[name] = (
                moved.get((name, FAILS), fails),
                moved.get((name, MENDED), mended),
            )
        return replace(self, rates=rates)

    def off(self, t) -> dict:
        """How likely each unit is to be down at ``t`` from new."""
        found = {}
        for name, (fails, mended) in self.rates.items():
            both = np.asarray(fails + mended)
            found[name] = fails / both * -np.expm1(-both * t)
            if name in self.failed:
                found[name] = found[name] + np.exp(-both * t)
        return found

    def spent(self, q) -> Any:
        """What an hour costs with each unit down with its chance."""
        paid = self.lost * self.plant.down(q)
        for name, (repair, down) in self.prices.items():
            up = 1 - q[name]
            paid = paid + repair * self.rates[name][0] * up + down * q[name]
        return paid

    def over(self, f: Callable, until: float, rate: float = 0.0):
        """``f(t)`` added up to ``until``, discounted at ``rate``: on
        pieces that double in length, from one far shorter than any time
        here."""
        ends = np.r_[0.0, until * 2.0 ** np.arange(-24, 1)]
        ends = np.unique(np.r_[ends, np.linspace(0, until, 9)])
        x, w = GAUSS
        half = np.diff(ends) / 2
        at = (ends[:-1, None] + half[:, None] * (1 + x)).ravel()
        heights = (half[:, None] * w).ravel() * np.exp(-rate * at)
        return sum(h * f(t) for h, t in zip(heights, at))

    def value(self, of: str, t: float = math.inf):
        """What is asked: ``of`` names the method."""
        if of == "mean_availability":
            return 1 - self.plant.down(self.off(math.inf))
        if of == "expected_cost_rate":
            return self.spent(self.off(math.inf))
        if of == "point_availability":
            return 1 - self.plant.down(self.off(t))
        if of == "mission_availability":
            return 1 - self.over(lambda x: self.plant.down(self.off(x)), t) / t

        def net(x):
            q = self.off(x)
            return self.earned * (1 - self.plant.down(q)) - self.spent(q)

        return self.over(net, t, self.discount)

    def turnover(self, t: float) -> float:
        """What is earned and spent, for a net value's size."""
        found = replace(self, lost=self.lost, earned=0.0)
        spent = -found.value("expected_npv", t)
        return float(2 * spent + self.value("expected_npv", t))


#: The methods that give a range, and by whom each is asked at a time.
RANGES = (
    "mean_availability",
    "point_availability",
    "mission_availability",
    "expected_cost_rate",
    "expected_npv",
)


def of_rates(rng, most: int = 4) -> Rates:
    """Up to ``most`` units of constant rates, with prices."""
    names, edges, votes = a_shape(rng, 1, most)
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    rates, paid = {}, {}
    for name in names:
        own = mean * float(10 ** rng.uniform(-0.3, 0.3))
        rates[name] = 1 / own, 1 / (own * float(10 ** rng.uniform(-4, 0)))
        paid[name] = 1000 * float(rng.uniform(0.1, 1)), 100 / mean
    lost = 1000 / mean * float(10 ** rng.uniform(-1, 3))
    earned = lost * float(10 ** rng.uniform(-1, 1))
    discount = 0.1 / mean * float(rng.uniform(0, 1))
    return Rates(rates, paid, edges, votes, lost, earned, discount)


def asked_range(rbd, of, t, known, given, **more):
    """What the package says of the range of a value."""
    ask = getattr(rbd, f"{of}_uncertainty")
    if of in ("mean_availability", "expected_cost_rate"):
        return ask(known, **more)
    if of == "expected_npv":
        more |= given
    return ask(t, known, **more)


def nested(known: Dict[Lever, Any]) -> dict:
    """What is known of each rate, as RePyability takes it."""
    found: dict = {}
    for (key, name), model in known.items():
        role, _, number = name.rpartition(".")
        found.setdefault(key, {}).setdefault(role, {})[number] = model
    return found


@drawn("closed form of units of constant rates, over each uniform rate")
def ranges_of_uniform_rates(rng):
    """The values of a system some of whose rates are known only to lie
    between two numbers: their mean, spread and percentiles."""
    system = of_rates(rng)
    rbd, levers = system.rbd(), dict(system_levers(system))
    picked = rng.choice(len(levers), int(rng.integers(1, 3)), replace=False)
    if len(picked) > len(levers):
        picked = picked[:1]
    n, of = 2_000, str(rng.choice(RANGES))
    if of != "mean_availability" and of != "expected_cost_rate":
        n = 300
    ends, known = {}, {}
    for i in picked:
        lever = list(levers)[i]
        about = float(rng.uniform(0.05, 0.9))
        low = levers[lever] * (1 - about)
        ends[lever] = low, levers[lever] * (1 + about) - low
        known[lever] = stats.uniform(*ends[lever])
    t = 1 / max(r for r, _ in system.rates.values())
    t *= float(10 ** rng.uniform(-2, 1))

    # Every pair of a great many rates evenly spaced.
    even = (np.arange(400) + 0.5) / 400
    grids = np.meshgrid(*[even] * len(ends), indexing="ij")
    moved = {
        lever: low + width * grid
        for (lever, (low, width)), grid in zip(ends.items(), grids)
    }
    every = np.sort(np.ravel(system.at(moved).value(of, t)))
    spread = float(every.std())
    given = {
        "discount_rate": system.discount,
        "value_rate": system.earned,
        "shares": False,
    }
    found = functools.cache(
        lambda: asked_range(
            rbd,
            of,
            t,
            nested(known),
            given,
            n_draws=n,
            seed=int(rng.integers(2**31)),
        )
    )
    said = f"{SAID}{of}_uncertainty "
    size = system.turnover(t) if of == "expected_npv" else None
    yield Answer(
        said + "nominal", lambda: found().nominal, system.value(of, t), size
    )
    # (What is left of the rounding of values that hardly differ.)
    least = 1e-9 * (size or float(np.abs(every).max()))
    yield Answer(
        said + "mean",
        lambda: found().mean,
        every.mean(),
        standard_error=max(spread / math.sqrt(n), least),
    )
    if spread < 1e3 * least:
        return
    fourth = float(((every - every.mean()) ** 4).mean())
    yield Answer(
        said + "std",
        lambda: found().std,
        spread,
        standard_error=math.sqrt((fourth - spread**4) / n) / 2 / spread,
    )
    levels = np.array([5.0, 25.0, 50.0, 95.0])
    yield Answer(
        said + "percentile",
        lambda: [
            np.searchsorted(every, found().percentile(level)) / len(every)
            for level in levels
        ],
        levels / 100,
        standard_error=np.sqrt(levels * (100 - levels) / n) / 100,
    )


def system_levers(system: Rates):
    """Each rate of a system, by its lever."""
    for name, (fails, mended) in system.rates.items():
        yield (name, FAILS), fails
        yield (name, MENDED), mended


@drawn("closed forms, and the delta method's and Sobol's own definitions")
def whose_uncertainty_it_is(rng):
    """How much of the variance of a system's value comes from each of
    its rates: by the delta method, and by Sobol's indices."""
    system = of_rates(rng)
    rbd, levers = system.rbd(), dict(system_levers(system))
    names = list(levers)
    rng.shuffle(names)
    names = names[: int(rng.integers(1, 4))]
    of = str(rng.choice(RANGES))
    t = 1 / max(r for r, _ in system.rates.values())
    t *= float(10 ** rng.uniform(-2, 1))
    known, ends, parts = {}, {}, {}
    for key, name in names:
        value, about = levers[key, name], float(rng.uniform(0.01, 0.5))
        ends[key, name] = value * (1 - about), 2 * about * value
        known[key, name] = stats.uniform(*ends[key, name])

        def moved(x, lever=(key, name)):
            return system.at({lever: x}).value(of, t)

        # (The width of a uniform, over the root of twelve.)
        change = slope(moved, value, value, 1e-4) * 2 * about / math.sqrt(12)
        parts[key] = parts.get(key, 0.0) + change**2
    whole = sum(parts.values())
    size = system.turnover(t) if of == "expected_npv" else 1.0
    if math.sqrt(whole) < 1e-7 * size:
        # What hardly moves at all is asked of a rate that matters.
        of, t = "mean_availability", math.inf
        system = Rates(
            {"a": (0.01, 1.0)}, {"a": (1.0, 1.0)}, *SHAPES["one"][1:], 1.0
        )
        rbd = system.rbd()
        known = {("a", FAILS): stats.uniform(0.005, 0.01)}
        ends = {("a", FAILS): (0.005, 0.01)}
        parts = {"a": (0.01 / math.sqrt(12) / 1.01**2) ** 2}
        whole = parts["a"]
    given = {"discount_rate": system.discount, "value_rate": system.earned}
    if of == "expected_npv":
        shares = functools.cache(
            lambda: asked_range(
                rbd, of, t, nested(known), given, n_draws=2, seed=0
            )
        )
        yield Answer(
            f"{SAID}expected_npv_uncertainty delta_variance",
            lambda: math.sqrt(shares().delta_variance),
            math.sqrt(whole),
        )
        yield Answer(
            f"{SAID}expected_npv_uncertainty variance_shares",
            lambda: [shares().variance_shares[key] for key in parts],
            [part / whole for part in parts.values()],
            size=1.0,
        )
        return
    asked = {"of": of}
    if of in ("point_availability", "mission_availability"):
        asked["x"] = t
    found = functools.cache(
        lambda: rbd.uncertainty_importance(uncertainty=nested(known), **asked)
    )
    said = f"{SAID}uncertainty_importance {of} "
    yield Answer(
        said + "deviation",
        lambda: math.sqrt(found().variance),
        math.sqrt(whole),
    )
    yield Answer(
        said + "shares",
        lambda: [found().first_order[key] for key in parts],
        [part / whole for part in parts.values()],
        size=1.0,
    )
    if of != "mission_availability":  # (Each draw takes the package long.)
        yield from by_draws(rng, rbd, system, of, t, known, ends, asked)


def by_draws(rng, rbd, system, of, t, known, ends, asked):
    """Sobol's indices, from their definitions, by Gauss's rule over the
    rates; their errors, from the estimates' own formulas (Jansen's) on
    draws made here."""
    keys = list(dict.fromkeys(key for key, _ in ends))
    x, w = np.polynomial.legendre.leggauss(9)
    grids = np.meshgrid(*[(1 + x) / 2] * len(ends), indexing="ij")
    each = {
        lever: low + width * grid
        for (lever, (low, width)), grid in zip(ends.items(), grids)
    }
    values = np.asarray(system.at(each).value(of, t))
    for _ in ends:
        assert values.ndim == len(ends)

    def mean(array, axes):
        for axis in sorted(axes, reverse=True):
            array = np.tensordot(array, w / 2, axes=(axis, 0))
        return array

    every = range(len(ends))
    middle = float(mean(values, every))
    values = values - middle
    whole = float(mean(values**2, every))
    first, total = [], []
    for key in keys:
        own = [i for i, (k, _) in enumerate(ends) if k == key]
        others = [i for i in every if i not in own]
        known_ = np.asarray(mean(values, others))
        first.append(float(mean(known_**2, range(known_.ndim))) / whole)
        rest = np.asarray(mean(values, own))
        total.append(1 - float(mean(rest**2, range(rest.ndim))) / whole)
    if math.sqrt(whole) < 1e-7 * abs(middle):
        return
    n = 100 if "x" in asked else 1_000

    def estimates(seed):
        draw = np.random.default_rng(seed).random((2, len(ends), n))
        at = [
            {
                lever: low + width * u
                for (lever, (low, width)), u in zip(ends.items(), half)
            }
            for half in draw
        ]
        a, b = (np.asarray(system.at(half).value(of, t)) for half in at)
        spread = np.var(np.r_[a, b], ddof=1)
        ones, alls = [], []
        for key in keys:
            mixed = {k: at[k[0] == key][k] for k in ends}
            ab = system.at(mixed).value(of, t)
            ones.append(1 - np.mean((b - ab) ** 2) / 2 / spread)
            alls.append(np.mean((a - ab) ** 2) / 2 / spread)
        return [*ones, *alls, spread / whole]

    errors = np.std([estimates(seed) for seed in range(100)], axis=0)
    seed = int(rng.integers(2**31))
    found = functools.cache(
        lambda: rbd.uncertainty_importance(
            uncertainty=nested(known),
            method="sobol",
            n_draws=n,
            seed=seed,
            **asked,
        )
    )
    yield Answer(
        f"{SAID}uncertainty_importance {of} by draws",
        lambda: [
            *(found().first_order[key] for key in keys),
            *(found().total[key] for key in keys),
            found().variance / whole,
        ],
        [*first, *total, 1.0],
        standard_error=np.maximum(errors, 1e-9),
    )


def of_the_nearest(given, right) -> np.ndarray:
    """For each right value, that of the ``given`` nearest to it which is
    furthest off; or itself, if none is nearest to it."""
    given, right = np.asarray(given, float), np.asarray(right, float)
    nearest = np.abs(given[:, None] - right).argmin(1)
    found = right.copy()
    for i, value in enumerate(right):
        own = given[nearest == i]
        if len(own):
            found[i] = own[np.abs(own - value).argmax()]
    return found


@drawn(HOW + ", for each of the models it may have")
def any_of_some_models(rng):
    """The values of a system a part of which may be either of two models:
    a unit's life or its repair, or how a common cause is shared."""
    if rng.random() < 0.4:
        yield from any_of_some_shares(rng)
        return
    tended = a_tended(rng)
    system, rbd = tended.priced.system, tended.priced.rbd()
    levers = [
        lever
        for lever in tended.levers
        if lever[1].rpartition(".")[0] in ("reliability", "repairability")
        and not lever[1].endswith(("f0", "lfp_p"))
    ]
    if not levers:
        levers = [next(iter(tended.levers))]
    name, own = lever = levers[int(rng.integers(len(levers)))]
    role, value = own.rpartition(".")[0], tended.levers[lever]
    each = [
        tended.moved(lever, value * by)
        for by in np.exp(rng.uniform(-0.7, 0.7, 2))
    ]
    models = [
        Tended.times(one.priced.system.units[name])[role].model()
        for one in each
    ]
    known = {name: {role: models}}
    steps = int(rng.integers(2, 256))
    t, seed = steps * system.step, int(rng.integers(2**31))
    asked = [
        ("mean_availability", 0, (), None),
        ("expected_cost_rate", 1, (), None),
    ]
    over_time = str(rng.choice(["x", "window", "npv"]))
    if over_time == "x":
        asked.append(("point_availability", 0, (t,), "x"))
    elif over_time == "window":
        asked.append(("mission_availability", 0, (t,), "window"))
    for method, i, args, at in asked:
        found = functools.cache(
            lambda method=method, args=args: getattr(
                rbd, f"{method}_uncertainty"
            )(*args, known, n_draws=5, seed=seed)
        )
        right = [one.rates(at, steps)[i] for one in (tended, *each)]
        if not i:
            right = [1 - down for down in right]
        said = f"{SAID}{method}_uncertainty "
        yield Answer(
            said + "nominal, of models",
            lambda found=found: found().nominal,
            right[0],
        )
        yield Answer(
            said + "samples",
            lambda found=found, right=right: of_the_nearest(
                found().samples, right[1:]
            ),
            right[1:],
        )
    if over_time != "npv":
        return
    rate, earned = a_rate(rng), tended.priced.lost * float(rng.uniform(0, 3))
    right, sizes = [], []
    for one in (tended, *each):
        priced = one.priced
        seen = worth(priced.system.chain(), rate).follow(
            [0, steps], system.step, priced.system.schedule(steps)
        )
        whole = -math.expm1(-rate * t) / rate if rate else t
        up = earned * (whole - seen.count("downtime")[-1])
        bill = priced.bill(lambda *_, seen=seen: seen.count)
        spent = math.fsum(amount[-1] for amount in bill.values())
        right.append(up - spent)
        sizes.append(up + spent)
    npv = functools.cache(
        lambda: rbd.expected_npv_uncertainty(
            t,
            known,
            discount_rate=rate,
            value_rate=earned,
            n_draws=5,
            seed=seed,
            shares=False,
        )
    )
    said = f"{SAID}expected_npv_uncertainty "
    yield Answer(
        said + "nominal, of models", lambda: npv().nominal, right[0], sizes[0]
    )
    yield Answer(
        said + "samples",
        lambda: of_the_nearest(npv().samples, right[1:]),
        right[1:],
        sizes[1:],
    )


def any_of_some_shares(rng):
    """The same of units that share crews or a common cause: of the
    members' repairs, or of the share of the failures that are common."""
    sharing = Sharing(rng)
    while not sharing.members:
        sharing = Sharing(rng)
    diagram, members = sharing.diagram(), sharing.members
    rbd = diagram.rbd()
    group = rbd.ccf_groups[0]
    own = str(rng.choice([MENDED, "ccf_beta"]))
    values = sharing.levers[members, own] * np.exp(rng.uniform(-0.7, 0.3, 3))
    values = [float(value) for value in values]
    if own == MENDED:
        repairs = [steady(value).model() for value in values]
        known: dict = {members: {"repairability": repairs}}
    else:
        known = {group: [BetaFactor(value) for value in values]}
    steps = int(10 ** rng.uniform(1, 4.3))
    seed = int(rng.integers(2**31))
    for method, args, when in (
        ("mean_availability", (), None),
        ("point_availability", (float(steps),), "x"),
        ("mission_availability", (float(steps),), "window"),
    ):
        right = [
            1 - sharing.down({(members, own): value}, when, steps)
            for value in values
        ]
        yield Answer(
            f"{SAID}{method}_uncertainty samples, together",
            lambda method=method, args=args, right=right: of_the_nearest(
                getattr(rbd, f"{method}_uncertainty")(
                    *args, known, n_draws=12, seed=seed
                ).samples,
                right,
            ),
            right,
        )


@problem(
    "closed form: a rate fitted to n failures is drawn log-normal about its "
    "estimate, log l's standard deviation 1 / sqrt(n)"
)
def two_pumps_on_record():
    """Two pumps, one enough, whose lives are known from one record of 400
    failures, 1,000 hours apart on average: a repair takes 100 hours."""
    record, mended = on_record(1000.0, 400), 1 / 100
    pump = {
        "reliability": record,
        "repairability": steady(mended).model(),
        "repair_cost": 500.0,
    }
    rbd = RepairableRBD(
        SHAPES["parallel"][1], {"a": pump, "b": pump}, downtime_cost_rate=2e3
    )
    levels = np.array([5.0, 50.0, 95.0])
    fails = np.exp(stats.norm.ppf(levels / 100) / 20) / 1000

    def down(rate, t=math.inf):
        both = rate + mended
        return rate / both * -np.expm1(-both * t)

    more = {"n_draws": 1024, "sampling": "sobol", "seed": 1}
    for method, args, right in (
        ("mean_availability", (), 1 - down(fails) ** 2),
        ("point_availability", (50.0,), 1 - down(fails, 50.0) ** 2),
        (
            "expected_cost_rate",
            (),
            2 * 500 * fails * (1 - down(fails)) + 2e3 * down(fails) ** 2,
        ),
    ):
        yield Answer(
            f"{SAID}{method}_uncertainty on record",
            lambda method=method, args=args: getattr(
                rbd, f"{method}_uncertainty"
            )(*args, **more).percentile(levels),
            np.sort(right),
        )
    # The delta method: each value's slope in the logarithm of the rate.
    for of, value in (
        ("mean_availability", lambda x: -down(math.exp(x) / 1000) ** 2),
        (
            "expected_cost_rate",
            lambda x: math.exp(x) * (1 - down(math.exp(x) / 1000))
            + 2e3 * down(math.exp(x) / 1000) ** 2,
        ),
    ):
        yield Answer(
            f"{SAID}uncertainty_importance {of} on record",
            lambda of=of: math.sqrt(
                rbd.uncertainty_importance(of=of).variance
            ),
            abs(slope(value, 0.0, 1.0)) / 20,
        )


# ----------------------------------------------------------------------
# How good each part must be
# ----------------------------------------------------------------------


def root(f: Callable, low: float, high: float) -> float:
    """Where the rising ``f`` is 0 between ``low`` and ``high``."""
    return float(optimize.brentq(f, low, high, xtol=1e-14, rtol=1e-14))


def spare(limit: float, fails: float) -> float:
    """How far a chance of failing is within a limit, by its logarithm."""
    return math.log(limit / max(fails, 1e-300))


class Bettered:
    """What is improved at a price: each number ``n`` of ``given``, ``(now,
    the least it can be, how steep)``, costs ``exp(steep u)`` where it is
    taken to ``(now + u least) / (1 + u)``. ``fails(numbers)`` is the
    system's chance of being down with them."""

    def __init__(self, given: Dict[Any, tuple], fails: Callable):
        self.given, self.fails = given, fails

    def price(self, numbers) -> float:
        """The logarithm of what the ``numbers`` cost in all."""
        paid = [
            steep * (now - numbers[key]) / (numbers[key] - least)
            for key, (now, least, steep) in self.given.items()
        ]
        return float(np.logaddexp.reduce(paid))

    def at(self, paid) -> dict:
        found = {}
        for (key, (now, least, steep)), z in zip(self.given.items(), paid):
            u = z / steep
            found[key] = (now + u * least) / (1 + u)
        return found

    def cheapest(self, limit: float) -> float:
        """The least logarithm of a price with the system down no more
        than ``limit`` of the time: the best of several searches."""
        many = len(self.given)

        def short(paid):
            """How far the design is within the limit, and how fast that
            grows with each price."""
            by = 1e-6 * np.maximum(paid, 1e-2)

            def off(z):
                return spare(limit, self.fails(self.at(z)))

            here = off(paid)
            rises = [
                (off(paid + step) - here) / step.sum() for step in np.diag(by)
            ]
            return here, np.array(rises)

        even = root(lambda z: short(np.full(many, math.exp(z)))[0], -40, 40)
        start, found = math.exp(even), math.inf
        shake = np.random.default_rng(0)
        for by in (0.0, 0.3, 1.0, 1.0, 2.0):
            begun = start * np.exp(by * shake.normal(size=many))
            got = optimize.minimize(
                lambda z: (
                    float(np.logaddexp.reduce(z)),
                    np.exp(z - np.logaddexp.reduce(z)),
                ),
                begun,
                jac=True,
                method="SLSQP",
                bounds=[(0, None)] * many,
                constraints={
                    "type": "ineq",
                    "fun": lambda z: short(z)[0],
                    "jac": lambda z: short(z)[1],
                },
                options={"ftol": 1e-13, "maxiter": 400},
            )
            if short(got.x)[0] > -1e-6:
                found = min(found, float(np.logaddexp.reduce(got.x)))
        return found


def bettered(said, better: Bettered, limit, numbers):
    """A design (``numbers()``) against the cheapest there is, and that it
    meets the target."""
    best = better.cheapest(limit)
    yield Answer(
        said + " target met",
        lambda: max(better.fails(numbers()), limit),
        limit,
    )
    yield Answer(
        said + " cost",
        lambda: math.exp(better.price(numbers()) - best),
        1.0,
    )


@drawn("each method's own rule, on each unit's renewal cycle")
def how_available(rng):
    """How available each unit must be for the system to reach a target,
    those that are replaced or tested on a plan kept as they are: improved
    alike, all alike, or at the least cost, in how long each lasts, in how
    fast each is mended, or both."""
    plant = a_plant(rng, 5)
    q = {name: one.rates["down"] for name, one in plant.units.items()}
    free = [
        name
        for name, one in plant.units.items()
        if one.every is None and one.repair
    ]
    if not free:
        plant = Plant(
            {"a": One(exponential(1000.0), exponential(50.0))},
            SHAPES["one"][1],
        )
        q, free = {"a": plant.units["a"].rates["down"]}, ["a"]
    rbd = plant.rbd()
    fixed = [name for name in free[1:] if rng.random() < 0.2]
    free = [name for name in free if name not in fixed]

    def down(changed):
        return plant.down({**q, **changed})

    now, least = down({}), down(dict.fromkeys(free, 0.0))
    if now - least < 1e-3 * now or now < 1e-9:
        fixed, free = [], [free[0]]
        plant = Plant(
            {"a": One(exponential(1000.0), exponential(50.0))},
            SHAPES["one"][1],
        )
        q, free = {"a": plant.units["a"].rates["down"]}, ["a"]
        rbd, now, least = plant.rbd(), down({}), 0.0
    share = float(10 ** rng.uniform(-2, -0.05))
    target = 1 - (least + (now - least) * share)
    limit = 1 - target
    means = {
        name: (
            (1 - one.life.dead) * one.life.mean,
            one.repair.mean if one.repair else 0.0,
        )
        for name, one in plant.units.items()
    }
    said = f"{SAID}availability_allocation "

    def allocated(right, method, **more):
        """An allocation beside the ``right`` chances of being down."""
        found = functools.cache(
            lambda: rbd.availability_allocation(
                target, method, fixed=fixed, **more
            )
        )
        yield Answer(
            said + method,
            lambda: [1 - found().availability[name] for name in free],
            [right[name] for name in free],
        )
        yield Answer(
            said + "mttf",
            lambda: [found().mttf[name] for name in free],
            [means[n][1] * (1 - right[n]) / right[n] for n in free],
        )
        yield Answer(
            said + "mttr",
            lambda: [found().mttr[name] for name in free],
            [means[n][0] * right[n] / (1 - right[n]) for n in free],
        )
        yield Answer(
            said + "system_availability",
            lambda: 1 - found().system_availability,
            limit,
        )

    weights = {name: float(rng.uniform(0.2, 3)) for name in free}

    def scaled(x):
        return {n: q[n] * math.exp(-math.exp(x) * weights[n]) for n in free}

    x = root(lambda x: spare(limit, down(scaled(x))), -40, 6)
    yield from allocated(scaled(x), "improvement", weights=weights)

    def alike(x):
        return dict.fromkeys(free, special.expit(-x))

    if down(alike(-40.0)) > limit:
        x = root(lambda x: spare(limit, down(alike(x))), -40, 40)
        yield from allocated(alike(x), "equal")

    # At the least cost, each to no more than a limit of its own.
    most = {
        name: q[name] * float(10 ** rng.uniform(-4, -0.5))
        for name in free
        if rng.random() < 0.6
    }
    ease = {name: float(rng.uniform(0, 0.95)) for name in free}
    maxima = {name: 1 - out for name, out in most.items()}
    better = Bettered(
        {
            name: (q[name], 1 - maxima.get(name, 1.0), 1 - ease[name])
            for name in free
        },
        down,
    )
    if down({n: 1 - maxima.get(n, 1.0) for n in free}) < 0.7 * limit:

        def chosen():
            found = rbd.availability_allocation(
                target,
                fixed=fixed,
                max_availabilities=maxima,
                feasibility=ease,
            )
            return {name: 1 - found.availability[name] for name in free}

        yield from bettered(said + "cost_based", better, limit, chosen)

    # The same of how long each lasts and how fast it is mended.
    levers = str(rng.choice(["both", "mttf", "mttr"]))
    given, options = {}, {"levers": levers, "fixed": fixed}
    for i, (kind, bound) in enumerate(
        (("mttf", "max_mttf"), ("mttr", "min_mttr"))
    ):
        easy = {name: float(rng.uniform(0, 0.95)) for name in free}
        limits = {
            name: means[name][i]
            * float(10 ** (rng.uniform(0.3, 4) * (1 if i == 0 else -1)))
            for name in free
            if rng.random() < 0.5
        }
        options |= {bound: limits, f"{kind}_feasibility": easy}
        if levers in ("both", kind):
            for name in free:
                start = means[name][i] if i else 1 / means[name][i]
                floor = limits.get(name, 0.0 if i else math.inf)
                floor = floor if i else 1 / floor
                given[name, i] = start, floor, 1 - easy[name]

    def with_means(numbers):
        """The system's chance of being down with each rate of failing and
        time to mend."""
        found = {}
        for name in free:
            odds = numbers.get((name, 0), 1 / means[name][0])
            odds *= numbers.get((name, 1), means[name][1])
            found[name] = odds / (1 + odds)
        return down(found)

    both = Bettered(given, with_means)
    if with_means({k: floor for k, (_, floor, _) in given.items()}) < (
        0.7 * limit
    ):
        found = functools.cache(
            lambda: rbd.mttf_mttr_allocation(target, **options)
        )

        def numbers():
            return {
                (name, i): found().mttr[name] if i else 1 / found().mttf[name]
                for name, i in given
            }

        yield from bettered(
            f"{SAID}mttf_mttr_allocation", both, limit, numbers
        )
        yield Answer(
            f"{SAID}mttf_mttr_allocation system_availability",
            lambda: max(1 - found().system_availability, limit),
            limit,
        )


@drawn("each method's own rule, every state counted")
def how_reliable(rng):
    """The chance of working that each part needs for the system to reach a
    target, from the chances they have."""
    names, edges, votes = a_shape(rng, 1, 5)
    one = One(exponential(1000.0), exponential(50.0))
    plant = Plant(dict.fromkeys(names, one), edges, votes)
    rbd, down = plant.rbd(), plant.down
    q = {name: float(10 ** rng.uniform(-4, -0.3)) for name in names}
    target = 1 - down(q) * float(10 ** rng.uniform(-3, -0.05))
    limit, current = 1 - target, {name: 1 - out for name, out in q.items()}
    weights = {name: float(rng.uniform(0.2, 3)) for name in names}

    def alike(x):
        return dict.fromkeys(names, special.expit(-x))

    same = root(lambda x: spare(limit, down(alike(x))), -40, 60)
    yield Answer(
        f"{SAID}equal_allocation",
        lambda: [1 - p for p in rbd.equal_allocation(target).values()],
        [alike(same)[name] for name in names],
    )

    def scaled(x):
        return {n: q[n] * math.exp(-math.exp(x) * weights[n]) for n in names}

    x = root(lambda x: spare(limit, down(scaled(x))), -40, 6)

    def improved():
        found = rbd.improvement_allocation(target, current, None, weights)
        return [1 - found[name] for name in names]

    yield Answer(
        f"{SAID}improvement_allocation", improved, [*scaled(x).values()]
    )

    # The least change of the log-odds, weighed, from an even chance.
    def odds(s):
        return dict(zip(names, special.expit(-np.asarray(s))))

    heavy = np.array([*weights.values()])

    def within(s):
        return spare(limit, down(odds(s)))

    if limit < 0.4:
        least = math.inf
        for by in (0.0, 0.3, 1.0):
            shake = np.random.default_rng(1).normal(size=len(names))
            got = optimize.minimize(
                lambda s: float(np.sum(s**2 / heavy)),
                same * np.exp(by * shake),
                method="SLSQP",
                constraints={"type": "ineq", "fun": within},
                options={"ftol": 1e-12, "maxiter": 400},
            )
            if within(got.x) > -1e-6:
                least = min(least, float(got.fun))
        simple = functools.cache(
            lambda: rbd.simple_allocation(target, weights)
        )
        yield Answer(
            f"{SAID}simple_allocation target met",
            lambda: max(down({n: 1 - simple()[n] for n in names}), limit),
            limit,
        )
        yield Answer(
            f"{SAID}simple_allocation",
            lambda: math.fsum(
                math.log(simple()[n] / (1 - simple()[n])) ** 2 / weights[n]
                for n in names
            ),
            least,
        )
    most = {name: q[name] * float(10 ** rng.uniform(-6, -3)) for name in names}
    ease = {name: float(rng.uniform(0, 0.95)) for name in names}
    maxima = {name: 1 - out for name, out in most.items()}
    better = Bettered(
        {n: (1 - current[n], 1 - maxima[n], 1 - ease[n]) for n in names}, down
    )
    if down(most) < 0.7 * limit:

        def chosen():
            found = rbd.cost_based_allocation(target, current, maxima, ease)
            return {name: 1 - found[name] for name in names}

        yield from bettered(
            f"{SAID}cost_based_allocation", better, limit, chosen
        )
    if not votes and len(plant.places.edges) == len(names) + 1:
        up = math.prod(current.values()) ** float(rng.uniform(0, 1))

        def raised(level):
            return [max(p, level) for p in current.values()]

        level = root(lambda x: math.log(math.prod(raised(x)) / up), 1e-9, 1)
        yield Answer(
            f"{SAID}minimum_effort_allocation",
            lambda: [
                1 - p
                for p in map(
                    rbd.minimum_effort_allocation(up, current).get, names
                )
            ],
            [1 - p for p in raised(level)],
        )


# ----------------------------------------------------------------------
# How many of each to fit
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Bought:
    """A unit as One, and what it costs to buy; ``tested``, one of a
    constant rate of failing."""

    one: One
    price: float

    def spec(self) -> dict:
        return {**self.one.spec(), "acquisition_cost": self.price}

    def all_down(self, copies: int) -> float:
        """The share of the time that so many copies are all down. Those of
        a tested unit are tested together, and are the likelier to be down
        the longer it is since the test."""
        one = self.one
        if not one.tested:
            return one.rates["down"] ** copies
        rate, every, dead = 1 / one.life.mean, one.every, one.life.dead
        lasts = math.exp(-rate * every)
        # One found failed is replaced by one that may be dead on arrival.
        at_first = dead * (1 - lasts) / (1 - dead * lasts)
        x, w = GAUSS
        ends = every * np.r_[0.0, 2.0 ** np.arange(-20, 1)]
        half = np.diff(ends) / 2
        t = ends[:-1, None] + half[:, None] * (1 + x)
        down = at_first - (1 - at_first) * np.expm1(-rate * t)
        return float((half @ (down**copies @ w)) / every)


@problem("closed form: the machine repair model, one repairman")
def a_pump_and_its_one_crew():
    """A pump with one crew to repair it: how many pumps to have, all to be
    repaired by that crew, for the least total cost over ten years."""
    fails, mended, years = 1 / 1000, 1 / 50, 87_600.0
    paid, price, lost = 500.0, 20_000.0, 1000.0

    def of(n):
        """The time down and the total cost of ``n`` pumps: ``k`` of them
        are down with a chance in proportion to ``n! / (n - k)! r ** k``."""
        terms = [math.perm(n, k) * (fails / mended) ** k for k in range(n + 1)]
        down = terms[n] / math.fsum(terms)
        busy = 1 - terms[0] / math.fsum(terms)
        rate = paid * mended * busy + lost * down
        return down, n * price + years * rate

    unit = a_component(fails, mended, repair_cost=paid, acquisition_cost=price)
    found = functools.cache(
        lambda: RepairableRBD(
            SHAPES["one"][1],
            {"a": unit},
            repair_crews=1,
            downtime_cost_rate=lost,
        ).allocate_redundancy(years)
    )
    best = min(range(1, 10), key=lambda n: of(n)[1])
    said = f"{SAID}allocate_redundancy with 1 crew, "
    yield Answer(said + "units", lambda: found().units["a"], best)
    yield Answer(said + "total_cost", lambda: found().total_cost, of(best)[1])
    yield Answer(
        said + "availability", lambda: 1 - found().availability, of(best)[0]
    )


@drawn("every number of copies tried, on each unit's renewal cycle")
def how_many_copies(rng):
    """How many copies of each unit to fit, for the least total cost or the
    greatest value over a time, the system at least so available or not."""
    kind = str(rng.choice(["alone", "crews", "cause"], p=[0.7, 0.15, 0.15]))
    if kind != "alone":
        yield from how_many_together(rng, kind)
        return
    plant = a_plant(rng, 4, tested=False)
    mean = max(one.life.mean for one in plant.units.values())
    horizon = mean * float(10 ** rng.uniform(-0.5, 2))
    if rng.random() < 0.4:
        name = str(rng.choice(list(plant.units)))
        every = mean * float(10 ** rng.uniform(-2, 0.5))
        dead = float(rng.uniform(0.01, 0.3)) if rng.random() < 0.3 else 0.0
        one = plant.units[name]
        plant.units[name] = replace(
            one,
            life=exponential(mean, dead=dead),
            repair=None,
            every=every,
            off=None,
            tested=True,
        )
    most = {name: int(rng.integers(1, 7)) for name in plant.units}
    units = {
        name: Bought(
            one,
            plant.lost * horizon * float(10 ** rng.uniform(-6, -1)),
        )
        for name, one in plant.units.items()
    }
    each = {
        name: [bought.all_down(n) for n in range(1, most[name] + 1)]
        for name, bought in units.items()
    }

    def spent(ways):
        """What they cost to buy, and to run a unit of time."""
        return (
            sum(n * units[i].price for i, n in ways.items()),
            sum(n * units[i].one.cost for i, n in ways.items()),
        )

    def down(ways):
        return plant.down(
            {name: each[name][n - 1] for name, n in ways.items()}
        )

    specs = {name: bought.spec() for name, bought in units.items()}
    specs |= {vote: PerfectReliability for vote in plant.votes}
    rbd = RepairableRBD(
        plant.edges, specs, k=plant.votes, downtime_cost_rate=plant.lost
    )
    yield from the_best_of(rng, rbd, most, spent, down, plant.lost, horizon)


def the_best_of(rng, rbd, most, spent, down, lost, horizon, kind="", **more):
    """The best of every design with up to ``most`` of each."""
    rate = 0.0
    if rng.random() < 0.5:
        rate = float(rng.uniform(0.01, 3)) / horizon
    lasts = -math.expm1(-rate * horizon) / rate if rate else horizon
    objective = str(rng.choice(["cost", "npv", "eac"]))
    value = 0.0
    if objective != "cost":
        value = lost * float(10 ** rng.uniform(-1, 1))
    every = {}
    for ways in itertools.product(*(range(1, n + 1) for n in most.values())):
        design = dict(zip(most, ways))
        bought, runs = spent(design)
        off = down(design)
        every[ways] = bought, runs + lost * off, off
    total = {w: b + lasts * (r + value * q) for w, (b, r, q) in every.items()}
    options = {}
    if rng.random() < 0.5:
        # A limit between two designs' times down, clear of both.
        levels = np.unique([q for *_, q in every.values()])
        apart = np.flatnonzero(levels[1:] > 1.001 * levels[:-1])
        apart = apart[levels[apart] > 1e-9]
        if len(apart):
            i = int(rng.choice(apart))
            limit = math.sqrt(levels[i] * levels[i + 1])
            options["min_availability"] = 1 - limit
            total = {w: c for w, c in total.items() if every[w][2] < limit}
    best = min(total.values())
    found = functools.cache(
        lambda: rbd.allocate_redundancy(
            horizon,
            max_units=dict(most),
            discount_rate=rate,
            objective=objective,
            value_rate=value,
            **options,
            **more,
        )
    )

    def chosen():
        return tuple(found().units[name] for name in most)

    said = f"{SAID}allocate_redundancy {kind}"
    yield Answer(said + objective, lambda: total.get(chosen(), math.inf), best)
    # What it says of its own choice.
    for field_, right in (
        (
            "total_cost",
            lambda: every[chosen()][0] + lasts * every[chosen()][1],
        ),
        ("acquisition_cost", lambda: every[chosen()][0]),
        ("cost_rate", lambda: every[chosen()][1]),
    ):
        yield Answer(
            said + field_,
            lambda field_=field_, right=right: getattr(found(), field_)
            / right(),
            1.0,
        )
    yield Answer(
        said + "availability",
        lambda: (1 - found().availability - every[chosen()][2])
        / max(every[chosen()][2], 1e-12),
        0.0,
        1.0,
    )
    if objective != "cost":

        def net():
            bought, runs, off = every[chosen()]
            earned = value * lasts * (1 - off)
            return (found().npv - earned + bought + lasts * runs) / (
                earned + bought + lasts * runs
            )

        yield Answer(said + "npv", net, 0.0, size=1.0)
        yield Answer(
            said + "eac", lambda: found().eac * lasts + found().npv, 0.0, best
        )


def how_many_together(rng, kind):
    """The same where the copies share one or two repair crews, or a cause
    common to all of two units' copies."""
    names, edges, votes = a_shape(rng, 1 if kind == "crews" else 2, 2)
    mean = a_mean(rng)
    rates = {
        name: 1 / (mean * math.exp(rng.uniform(-0.5, 0.5))) for name in names
    }
    if kind == "cause":
        rates = dict.fromkeys(names, 1 / mean)
    mended = {
        n: rates[n] / float(10 ** rng.uniform(-2.5, -0.3)) for n in names
    }
    beta = float(rng.uniform(0.01, 0.3))
    if kind == "cause":
        mended = dict.fromkeys(names, mended[names[0]])
    crews = int(rng.integers(1, 3)) if kind == "crews" else None
    most = dict.fromkeys(names, 4 if len(names) == 1 else 2)
    horizon = mean * float(10 ** rng.uniform(0, 2))
    lost = float(10 ** rng.uniform(0, 4))
    price = {
        n: lost * horizon * float(10 ** rng.uniform(-4, -1)) for n in names
    }
    repair = {n: lost * mean * float(10 ** rng.uniform(-4, -1)) for n in names}

    @functools.cache
    def counted(ways):
        """The share of the time down, and each unit's repairs a unit of
        time, from every state of all the copies."""
        copies = {
            (name, i): name for name, n in zip(names, ways) for i in range(n)
        }
        own = 1 - beta if kind == "cause" else 1.0
        causes = [
            (own * rates[name], (copy,)) for copy, name in copies.items()
        ]
        if kind == "cause":
            causes.append((beta / mean, tuple(copies)))
        part = Crewed(
            tuple(copies),
            tuple(causes),
            {copy: mended[name] for copy, name in copies.items()},
            crews,
        )
        places = System(dict.fromkeys(names), edges, votes)

        def down(state):
            up = {copies[copy] for copy in part.up(state)}
            return {} if places.works(up) else {"downtime": 1.0}

        chain = Chain(
            dict((s, c) for c, s, _ in part.begins()),
            lambda state: [
                (each.size, each.after, each.counts)
                for each in part.moves(state)
            ],
            down,
        )
        ever = chain.long_run()
        repairs = dict.fromkeys(names, 0.0)
        for copy, name in copies.items():
            repairs[name] += ever.get((copy, "corrective"), 0.0)
        return ever.get("downtime", 0.0), repairs

    def spent(design):
        _, repairs = counted(tuple(design.values()))
        return (
            sum(n * price[name] for name, n in design.items()),
            sum(repair[name] * often for name, often in repairs.items()),
        )

    specs: dict = {
        name: a_component(
            rates[name],
            mended[name],
            repair_cost=repair[name],
            acquisition_cost=price[name],
        )
        for name in names
    }
    specs |= {vote: PerfectReliability for vote in votes}
    options: dict = {}
    if kind == "crews":
        options["repair_crews"] = crews
    else:
        options["ccf_groups"] = [CCFGroup(list(names), BetaFactor(beta))]
    rbd = RepairableRBD(
        edges, specs, k=votes, downtime_cost_rate=lost, **options
    )
    yield from the_best_of(
        rng,
        rbd,
        most,
        spent,
        lambda design: counted(tuple(design.values()))[0],
        lost,
        horizon,
        f"with {crews} crews, " if crews else "with a common cause, ",
    )


@drawn("every number of trains tried, and every state of them counted")
def how_many_trains(rng):
    """How many trains, each a pump and its motor, to have where two of
    three are needed: copies of one, for the least total cost."""
    mean = a_mean(rng)
    horizon = mean * float(10 ** rng.uniform(0, 2))
    lost = float(10 ** rng.uniform(0, 4))
    pump, motor = (
        Bought(
            replace(
                a_one(
                    rng, "mended", mean * float(10 ** rng.uniform(-0.3, 0.3))
                ),
                repair=exponential(mean * float(10 ** rng.uniform(-4, -0.5))),
                prices=(lost * mean * float(10 ** rng.uniform(-4, -1)), 0, 0),
            ),
            lost * horizon * float(10 ** rng.uniform(-6, -1)),
        )
        for _ in range(2)
    )
    places = range(3)
    rbd = RepairableRBD(
        [("s", f"pump {i}") for i in places]
        + [(f"pump {i}", f"motor {i}") for i in places]
        + [(f"motor {i}", "t") for i in places],
        {f"pump {i}": pump.spec() for i in places}
        | {f"motor {i}": motor.spec() for i in places},
        k={"t": 2},
        downtime_cost_rate=lost,
    )
    p, m = pump.one.rates["down"], motor.one.rates["down"]
    out, both = p + m - p * m, (pump, motor)

    def down(design):
        # Fewer than two of them work.
        n = design["train"] + 2
        return out**n + n * (1 - out) * out ** (n - 1)

    yield from the_best_of(
        rng,
        rbd,
        {"train": 5},
        lambda design: (
            (design["train"] + 2) * sum(b.price for b in both),
            (design["train"] + 2) * sum(b.one.cost for b in both),
        ),
        down,
        lost,
        horizon,
        trains={"train": ["pump 0", "motor 0"]},
    )


# ----------------------------------------------------------------------
# How often to test
# ----------------------------------------------------------------------


@drawn(HOW + ", for every choice of intervals")
def how_often_to_test(rng):
    """How often to test each of up to three units whose failures are
    hidden, of the intervals a calendar allows, and when first: for the
    least cost, the least time down, or the greatest worth."""
    names, edges, votes = a_shape(rng, 1, 3)
    mean = float(1000 * 10 ** rng.uniform(-1, 2))
    step = few_digits(mean * float(10 ** rng.uniform(-2, -0.3)) / 12)
    timed = rng.random() < 0.3 and len(names) < 3
    units, paid = {}, {}
    for name in names:
        own, off, mends = (
            mean * float(10 ** rng.uniform(-0.3, 0.3)),
            None,
            None,
        )
        dead = 0.0
        if timed:
            off, mends = steady(4 / step), steady(1 / step / 2)
        elif rng.random() < 0.3:
            dead = float(rng.uniform(0.01, 0.3))
        life = replace(steady(1 / own), at_once=dead)
        # (Dead on arrival, fewer are left to last.)
        life = replace(life, routes=((1 - dead, 1, 1 / own),))
        units[name] = Unit(life, mends, tested=(24, 24, off, 1.0, 1))
        planned, unplanned = prices(rng)
        paid[name] = dict.fromkeys(
            ("replace_cost", "preventive", "acquisition_cost"), 0.0
        ) | {
            "repair_cost": unplanned,
            "inspection": planned,
            "downtime_cost": unplanned / mean * float(rng.uniform(0, 3)),
        }
    lost = unplanned / mean * float(10 ** rng.uniform(-1, 3))
    priced = Priced(System(units, edges, votes, step), paid, lost)
    allowed = {
        name: sorted(
            int(n)
            for n in rng.choice(
                [12, 24, 36, 48, 96] if not timed else [24, 48, 96],
                3 if len(names) < 3 else 2,
                replace=False,
            )
        )
        for name in names
    }
    shares = [0.0]
    if 1 < len(names) < 3 and rng.random() < 0.4:
        shares = [0.0, 0.5]
    objective = str(rng.choice(["cost", "eac", "npv"], p=[0.6, 0.2, 0.2]))
    if timed:
        objective = "cost"
    rate, earned, until = 0.0, 0.0, 0
    if objective != "cost":
        rate = float(rng.uniform(0.01, 1)) / mean
        earned = lost * float(10 ** rng.uniform(-1, 1))
        until = 24 * int(rng.integers(4, 30)) + 5

    @functools.cache
    def worth_of(ways, offs):
        """The share of the time down, the cost a unit of time, and what
        the objective comes to."""
        each = {
            name: replace(
                units[name],
                tested=(n, int(n * by) or n, *units[name].tested[2:]),
            )
            for name, n, by in zip(names, ways, offs)
        }
        system = System(each, edges, votes, step)
        here = replace(priced, system=system)
        chain, period = system.chain(), system.period
        ever = chain.long_run(step, period, system.schedule(period))
        bill = here.bill(lambda *_: lambda name: ever.get(name, 0.0))
        down, cost = ever.get("downtime", 0.0), math.fsum(bill.values())
        if objective == "npv":
            seen = worth(chain, rate).follow(
                [until], step, system.schedule(until)
            )
            spent = math.fsum(
                amount[0]
                for amount in here.bill(lambda *_: seen.count).values()
            )
            lasts = -math.expm1(-rate * until * step) / rate
            up = lasts - seen.count("downtime")[0]
            return down, cost, spent - earned * up, spent + earned * up
        if objective == "eac":
            own = sum(
                discounted(each[name], paid[name], step, rate)
                for name in names
            )
            net = own + lost * down - earned * (1 - down)
            return down, cost, net, own + lost * down + earned
        return down, cost, cost, cost

    every = {
        (ways, offs): worth_of(ways, offs)
        for ways in itertools.product(*allowed.values())
        # (The first unit's tests stay from 0, as the method says.)
        for offs in itertools.product([0.0], *[shares] * (len(names) - 1))
    }
    options, merit = {}, 2
    aim = str(rng.choice(["none", "available", "cheap"]))
    column = {"none": None, "available": 0, "cheap": 1}[aim]
    kept = every
    if aim == "cheap" and objective != "cost":
        column = None
    if column is not None:
        levels = np.unique([value[column] for value in every.values()])
        apart = np.flatnonzero(levels[1:] > 1.001 * levels[:-1])
        if len(apart):
            i = int(rng.choice(apart))
            limit = math.sqrt(levels[i] * levels[i + 1])
            kept = {w: v for w, v in every.items() if v[column] < limit}
            if aim == "available":
                options["min_availability"] = 1 - limit
            else:
                options["max_cost_rate"], merit = limit, 0
    if len(shares) > 1:
        options["offset_shares"] = "stagger"
    if objective != "cost":
        options |= {
            "objective": objective,
            "discount_rate": rate,
            "value_rate": earned,
        }
    if objective == "npv":
        options["horizon"] = until * step
    rbd = priced.rbd()
    plan = functools.cache(
        lambda: rbd.optimal_inspection_intervals(
            allowed={n: [e * step for e in allowed[n]] for n in names},
            **options,
        )
    )

    def chosen():
        ways = tuple(round(plan().intervals[n] / step) for n in names)
        offs = tuple(
            round(plan().offsets[n] / plan().intervals[n], 6) for n in names
        )
        return ways, offs

    best = min(value[merit] for value in kept.values())
    size = None
    if merit == 2:
        size = min(v[3] for v in kept.values() if v[2] == best)
    said = f"{SAID}optimal_inspection_intervals "
    yield Answer(
        said + ("time down" if merit == 0 else objective),
        lambda: kept[chosen()][merit] if chosen() in kept else math.inf,
        best,
        size,
    )
    yield Answer(
        said + "cost_rate and availability",
        lambda: [
            plan().cost_rate / every[chosen()][1],
            (1 - plan().availability) / every[chosen()][0],
        ],
        1.0,
    )
    if objective != "cost":
        sign = -1 if objective == "npv" else 1
        yield Answer(
            f"{said}{objective} objective_value",
            lambda: (sign * plan().objective_value - every[chosen()][2])
            / every[chosen()][3],
            0.0,
            1.0,
        )


def discounted(unit: Unit, paid: dict, step: float, rate: float) -> float:
    """The steady cost, for ever, worth what a tested unit of a constant
    rate costs from new, discounted: from what it is worth at the start of
    an interval between tests, up or dead on arrival."""
    every, dead = unit.tested[0] * step, unit.life.at_once
    ((_, _, fails),) = unit.life.routes
    test, repair = paid["inspection"], paid["repair_cost"]
    hour, later = paid["downtime_cost"], math.exp(-rate * every)
    lasts = math.exp(-fails * every)
    whole = -math.expm1(-rate * every) / rate
    up = -math.expm1(-(rate + fails) * every) / (rate + fails)
    # What it is worth up, and down: ``v = a + later * b @ v``.
    first = np.array(
        [
            hour * (whole - up) + later * (test + (1 - lasts) * repair),
            hour * whole + later * (test + repair),
        ]
    )
    new = np.array([1 - dead, dead])
    goes = np.array([[lasts, 0.0], [0.0, 0.0]])
    goes += np.outer([1 - lasts, 1.0], new)
    found = np.linalg.solve(np.eye(2) - later * goes, first)
    return float(rate * (new @ found))


# ----------------------------------------------------------------------
# How sure to be of the time down, and when to run harder
# ----------------------------------------------------------------------


class TimeDown:
    """How the time a system of units of constant rates is down by ``t``
    is spread, from new.

    Every state is looked at at the times of a Poisson process, faster
    than any changes; how many of the stretches between its times are
    spent down is counted state by state, and any ``k`` of the ``n + 1``
    stretches ``n`` times make are a share of the time as the ``k``-th of
    ``n`` random numbers is spread (E. de Souza e Silva and H. R. Gail,
    'Calculating cumulative operational time distributions of repairable
    computer systems', IEEE Transactions on Computers C-35(4), 1986, pages
    322-332)."""

    def __init__(self, units: list, works: Callable, t: float):
        states = list(itertools.product((True, False), repeat=len(units)))
        rates = np.zeros((len(states),) * 2)
        for i, state in enumerate(states):
            for j, (fails, mended) in enumerate(units):
                then = (*state[:j], not state[j], *state[j + 1 :])
                rates[i, states.index(then)] = fails if state[j] else mended
        self._follow(rates, [not works(state) for state in states], t)

    @classmethod
    def of(cls, part, works: Callable, t: float) -> "TimeDown":
        """The same of the units of a ``part`` that may wait for each
        other, ``works(up)`` with those ``up``."""
        chain = Chain(
            {state: chance for chance, state, _ in part.begins()},
            lambda state: [(c.size, c.after, {}) for c in part.moves(state)],
        )
        rates = chain.rates - np.diag(chain.rates.diagonal())
        found = object.__new__(cls)
        down = [not works(part.up(state)) for state in chain.states]
        found._follow(rates, down, t)
        return found

    def _follow(self, rates, down, t: float) -> None:
        """From the first state: the ``rates`` between them, and which of
        them are ``down``."""
        self.t, down = t, np.array(down)
        out = rates.sum(1)
        fast = 1.02 * float(out.max())
        moves = rates / fast + np.diag(1 - out / fast)
        most = int(stats.poisson.isf(1e-14, fast * t)) + 2
        self.often = stats.poisson.pmf(np.arange(most), fast * t)
        # How likely each state is with each number of stretches down.
        row = np.zeros((most + 1, len(rates)))
        row[int(down[0]), 0] = 1.0
        self.counts = np.zeros((most, most + 1))
        for n in range(most):
            self.counts[n] = row.sum(1)
            row = row @ moves
            row[1:, down] = row[:-1, down]
            row[0, down] = 0.0

    def within(self, x: float) -> float:
        """The chance that it is down no longer than ``x``."""
        share = min(x / self.t, 1.0)
        if share >= 1:
            return 1.0
        n = np.arange(len(self.often))[:, None]
        k = np.arange(self.counts.shape[1])[None, :]
        inner = (k > 0) & (k < n + 1)
        chance = np.where(k == 0, 1.0, 0.0)
        shape = np.where(inner, k, 1), np.where(inner, n + 1 - k, 1)
        chance = np.where(inner, special.betainc(*shape, share), chance)
        return float(self.often @ (self.counts * chance).sum(1))

    @functools.cached_property
    def moments(self) -> Tuple[float, float]:
        """Its mean and its standard deviation: ``k`` of ``n + 1``
        stretches are ``k / (n + 1)`` of the time, on average."""
        n = np.arange(len(self.often))[:, None]
        k = np.arange(self.counts.shape[1])[None, :]
        weights = self.often[:, None] * self.counts
        mean = float((weights * k / (n + 1)).sum())
        square = float((weights * k * (k + 1) / (n + 1) / (n + 2)).sum())
        return self.t * mean, self.t * math.sqrt(square - mean**2)


class Hidden:
    """How the time that a unit of a constant rate is down by ``t`` is
    spread, where each failure waits for the next of the tests, one each
    ``every``, and is mended by it in no time.

    New or not at a test, it is down for ``every`` less its life if that is
    shorter, so the time down is a sum of as many alike and independent
    parts as there are tests (and the last, cut short by ``t``). Each is
    laid out in cells, a chance shared between the two ends of its cell so
    as to keep its mean, and their sum taken by Fourier's transform."""

    CELLS = 4096

    def __init__(self, fails: float, every: float, t: float):
        self.t, whole = t, math.floor(t / every)
        self.step = every / self.CELLS
        size = 2 ** math.ceil(math.log2((whole + 1) * self.CELLS + 2))
        found = np.ones(size // 2 + 1, complex)
        for length, many in ((every, whole), (t - whole * every, 1)):
            if length > 0:
                found *= np.fft.rfft(self._part(fails, length), size) ** many
        self.chances = np.maximum(np.fft.irfft(found, size), 0.0)
        self.at = np.arange(size) * self.step

    def _part(self, fails: float, length: float) -> np.ndarray:
        ends = np.append(np.arange(0, length, self.step), length)
        lasts = np.exp(-fails * (length - ends))
        found = np.zeros(len(ends) + 1)
        found[0] = lasts[0]
        # The mean time down of those that fail so as to fall in a cell.
        mass = np.diff(lasts)
        mean = np.diff((ends - 1 / fails) * lasts)
        above = (mean - ends[:-1] * mass) / self.step
        found[:-2] += mass - above
        found[1:-1] += above
        return found

    def within(self, x: float) -> float:
        """(Between two of its points, on a line.)"""
        return float(np.interp(x, self.at, np.cumsum(self.chances)))

    @functools.cached_property
    def moments(self) -> Tuple[float, float]:
        mean = float(self.at @ self.chances)
        square = float((self.at - mean) ** 2 @ self.chances)
        return mean, math.sqrt(square)


def worst(spread, level: float) -> Tuple[float, float]:
    """The mean of the worst share of what is ``spread`` so, beyond its
    quantile at ``level``, and the standard deviation of what each run adds
    to an estimate of it."""
    start = 0.0
    if spread.within(0.0) < level:
        start = root(lambda x: spread.within(x) - level, 0.0, spread.t)
    x, w = GAUSS
    ends = (
        np.linspace(start, spread.t, 41)
        if start
        else np.r_[0.0, spread.t * 2.0 ** np.arange(-16, 1)]
    )
    half = np.diff(ends) / 2
    at = (ends[:-1, None] + half[:, None] * (1 + x)).ravel()
    beyond = (half[:, None] * w).ravel() * np.array(
        [1 - spread.within(each) for each in at]
    )
    mean = float(beyond.sum())
    square = float(2 * (beyond @ (at - start)))
    return start + mean / (1 - level), math.sqrt(square - mean**2) / (
        1 - level
    )


@problem("closed form: one that fails once, and is not mended in the time")
def the_time_down_of_one():
    """The reference's own check: a unit all but never mended is down from
    its failure on, and one of a pair in series is down as one that fails
    twice as often."""
    down = TimeDown([(1e-3, 1e-13)], lambda state: state[0], 1000.0)
    x = [100.0, 500.0, 900.0]
    rbd = RepairableRBD(
        SHAPES["one"][1],
        {"a": a_component(1e-3, 1 / 50, acquisition_cost=1.0)},
    )
    given = [down.within(each) for each in x]
    right = [math.exp(-1e-3 * (1000 - each)) for each in x]
    assert np.allclose(given, right, rtol=1e-9)
    lost = -math.expm1(-1.0) * 1000
    assert math.isclose(down.moments[0], 1000 - lost, rel_tol=1e-9)
    # One that is never down longer than the time there is.
    found = rbd.least_spend_for_downtime(
        1000.0, 1000.0, redundancy={"a": 1.0}, mc_samples=200, seed=1
    )
    yield Answer(
        f"{SAID}least_spend_for_downtime spend, nothing needed",
        found.design.spend,
        0.0,
    )


@problem("closed form: each unit alone, up or down at constant rates")
def a_pump_and_a_valve_copied():
    """A pump feeding a valve, both given a copy: either pump serves either
    valve, so the system is down with both pumps or both valves."""
    fails, mended, t = 1 / 1000, 1 / 100, 1e5
    unit = a_component(fails, mended)
    rbd = RepairableRBD(SHAPES["series"][1], {"a": unit, "b": unit})
    pair = Rates(
        dict.fromkeys("abcd", (fails, mended)),
        dict.fromkeys("abcd", (0.0, 0.0)),
        *SHAPES["two pairs"][1:],
        0.0,
    )
    found = rbd.least_spend_for_downtime(
        t,
        1.0,
        redundancy={"a": 1.0, "b": 1.0},
        max_units={"a": 1, "b": 1},
        mc_samples=1_000,
        seed=1,
    )
    (both,) = (d for d in found.frontier if set(d.copies.values()) == {1})
    exact = TimeDown(
        [(fails, mended)] * 4,
        lambda up: (up[0] or up[1]) and (up[2] or up[3]),
        t / 10,
    )
    yield Answer(
        f"{SAID}least_spend_for_downtime mean_hours, a pump and a valve",
        both.unplanned["mean_hours"],
        t * (1 - pair.value("mission_availability", t)),
        # (Over ten times as long, the spread is the root of ten as wide.)
        standard_error=exact.moments[1] * math.sqrt(10 / 1_000),
    )


@problem("closed form: so many of alike units up, by the binomial")
def a_copy_beside_a_vote():
    """Three alike pumps, two needed, and a copy of one. As a node's copy
    it stands in for that pump, one vote between them; as a train's, or in
    the least spend for a time down, it has a vote of its own."""
    fails, mended, t = 1 / 1000, 1 / 100, 1e5
    unit = a_component(fails, mended, acquisition_cost=1.0)
    _, edges, _ = SHAPES["two of three"]
    rbd = RepairableRBD(
        edges,
        dict.fromkeys("abc", unit) | {"v": PerfectReliability},
        k={"v": 2},
        downtime_cost_rate=1.0,
    )
    q = fails / (fails + mended)
    shared = (1 - q**2) * q**2 + q**2 * (1 - (1 - q) ** 2)
    own = q**4 + 4 * q**3 * (1 - q)
    said = f"{SAID}allocate_redundancy availability, "
    yield Answer(
        said + "a node beside a vote",
        lambda: 1
        - rbd.allocate_redundancy(1e9, nodes=["a"], max_units=2).availability,
        shared,
    )
    yield Answer(
        said + "a train beside a vote",
        lambda: 1
        - rbd.allocate_redundancy(
            1e9, trains={"one": ["a"]}, max_units=2
        ).availability,
        own,
    )
    exact = TimeDown([(fails, mended)] * 4, lambda up: sum(up) >= 2, t / 10)
    found = rbd.least_spend_for_downtime(
        t,
        1.0,
        redundancy={"a": 1.0},
        max_units={"a": 1},
        mc_samples=1_000,
        seed=1,
    )
    # (From new to the long run takes a time of 1 / (l + m) at most.)
    yield Answer(
        f"{SAID}least_spend_for_downtime mean_hours, a copy beside a vote",
        found.frontier[-1].unplanned["mean_hours"],
        t * own,
        standard_error=exact.moments[1] * math.sqrt(10 / 1_000),
    )


@problem("the time down's distribution, every state followed")
def the_cheapest_that_will_do():
    """A copy of a unit at 917, or a better unit at 263 (each copy its own
    price too): the copy alone keeps to the limit, and the better unit,
    then a copy of it, costs half as much again."""
    a, b, better = (1 / 900, 1 / 310), (1 / 770, 1 / 66), 1 / 2015
    horizon, limit = 2117.0, 545.0
    rbd = RepairableRBD(
        SHAPES["series"][1], {"a": a_component(*a), "b": a_component(*b)}
    )
    found = rbd.least_spend_for_downtime(
        horizon,
        limit,
        level=0.8,
        redundancy={"a": 917.0},
        max_units={"a": 1},
        upgrades={"a": {"reliability": steady(better).model(), "cost": 263.0}},
        mc_samples=4_000,
        seed=1,
    )

    def keeps(*units):
        """How sure one is to keep to the limit with these for the first."""
        down = TimeDown(
            [*units, b], lambda up: any(up[:-1]) and up[-1], horizon
        )
        return down.within(limit)

    assert keeps(a) < keeps((better, a[1])) < 0.78 and keeps(a, a) > 0.83
    yield Answer(
        f"{SAID}least_spend_for_downtime spend, a copy or a better unit",
        found.design.spend,
        917.0,
    )


@drawn("the time down's distribution, every state followed")
def sure_of_the_time_down(rng):
    """The least to spend on copies of up to three units, and on better
    ones, to be so sure that the system is down no longer than a limit."""
    names, edges, votes = a_shape(rng, 1, 3)
    mean = a_mean(rng)
    rates = {}
    for name in names:
        own = mean * float(10 ** rng.uniform(-0.3, 0.3))
        rates[name] = 1 / own, 1 / (own * float(10 ** rng.uniform(-1.5, -0.3)))
    horizon = mean * float(rng.uniform(1, 5))
    price = {name: float(rng.integers(100, 1000)) for name in names}
    better = {name: float(rng.integers(100, 1000)) for name in names[:1]}
    longer = float(rng.uniform(1.5, 5))
    if len(names) > 2 or rng.random() < 0.5:
        better = {}
    most = 2 if len(names) == 1 else 1
    places = System(dict.fromkeys(names), edges, votes)

    @functools.cache
    def spread(ways):
        """The time down with so many copies more of each, and which of
        them are of the better units."""
        units, whose = [], []
        for name, (copies, good) in zip(names, ways):
            fails, mended = rates[name]
            units += [(fails / (longer if good else 1), mended)] * (copies + 1)
            whose += [name] * (copies + 1)

        def works(state):
            if votes:  # Two of all there are, each copy with its own vote.
                return sum(state) >= 2
            return places.works({n for n, up in zip(whose, state) if up})

        return TimeDown(units, works, horizon)

    def spend(ways):
        return sum(
            copies * price[name] + good * better.get(name, 0.0) * (copies + 1)
            for name, (copies, good) in zip(names, ways)
        )

    every = [
        ways
        for ways in itertools.product(
            *(
                list(
                    itertools.product(
                        range(most + 1), range(2 if n in better else 1)
                    )
                )
                for n in names
            )
        )
    ]
    level, n = float(rng.choice([0.8, 0.9, 0.95])), 1_000
    # A limit that some design keeps to, and the system as it is does not.
    middle = every[int(rng.integers(1, len(every)))]
    limit = (
        root(lambda x: spread(middle).within(x) - level - 0.03, 0.0, horizon)
        if spread(middle).within(0.0) < level + 0.03
        else 0.02 * horizon
    )
    offers = {
        name: {
            "reliability": steady(rates[name][0] / longer).model(),
            "cost": c,
        }
        for name, c in better.items()
    }
    rbd = RepairableRBD(
        edges,
        {name: a_component(*rates[name]) for name in names}
        | {vote: PerfectReliability for vote in votes},
        k=votes,
    )
    found = rbd.least_spend_for_downtime(
        horizon,
        limit,
        level=level,
        redundancy=price,
        max_units=dict.fromkeys(names, most),
        upgrades=offers or None,
        mc_samples=n,
        seed=int(rng.integers(2**31)),
    )

    def ways_of(design):
        return tuple(
            (design.copies[name], int(bool(design.upgrades.get(name))))
            for name in names
        )

    said = f"{SAID}least_spend_for_downtime "
    error = math.sqrt(level * (1 - level) / n)
    for design in found.frontier:
        ways = ways_of(design)
        yield Answer(said + "spend of a design", design.spend, spend(ways))
        middle_, about = spread(ways).moments
        if spread(ways).within(0.0) < 0.95:
            yield Answer(
                said + "mean_hours",
                design.unplanned["mean_hours"],
                middle_,
                standard_error=about / math.sqrt(n),
            )
        if spread(ways).within(0.0) < level - 5 * error:
            yield Answer(
                said + "estimate",
                spread(ways).within(design.estimate),
                level,
                standard_error=error,
            )
    # What its bound allows for: the runs' own luck, once in twenty.
    margin = 1.645 * error
    sure = [
        w
        for w in every
        if spread(w).within(limit) > level + margin + 5 * error
    ]
    if sure:
        yield Answer(said + "met", float(found.met), 1.0)
        least = min(map(spend, sure))
        yield Answer(said + "spend", max(found.design.spend, least), least)
    if found.met:
        kept = spread(ways_of(found.design)).within(limit)
        yield Answer(
            said + "kept to",
            min(kept, level + margin),
            level + margin,
            standard_error=error,
        )


class Either:
    """How the time down is spread where the system is any of a few, each
    as likely: ``draws`` of them are drawn, and share the runs."""

    def __init__(self, spreads, draws: int, n: int):
        self.spreads, self.draws, self.n = spreads, draws, n
        self.t = spreads[0].t

    def within(self, x: float) -> float:
        """The chance that it is down no longer than ``x``."""
        return float(np.mean([each.within(x) for each in self.spreads]))

    def luck(self, x: float) -> float:
        """The standard error of the share of runs that are."""
        shares = np.array([each.within(x) for each in self.spreads])
        own = np.mean(shares * (1 - shares)) / self.n
        return math.sqrt(own + shares.var() / self.draws)

    @property
    def moments(self) -> Tuple[float, float]:
        """Its mean, and the standard deviation of runs that each drew a
        system of its own and would leave the mean as uncertain."""
        means, each = np.array([one.moments for one in self.spreads]).T
        own = np.mean(each**2) / self.n + means.var() / self.draws
        return float(means.mean()), math.sqrt(own * self.n)


class Seen:
    """How a time down is spread, of the many plays ``downs`` of a time
    ``t``."""

    def __init__(self, downs, t: float):
        self.downs, self.t = np.sort(downs), t

    def within(self, x: float) -> float:
        """The share of them down no longer than ``x``."""
        return np.searchsorted(self.downs, x, side="right") / len(self.downs)

    @property
    def moments(self) -> Tuple[float, float]:
        """Their mean and their standard deviation."""
        return float(self.downs.mean()), float(self.downs.std())


def luck(spread, x: float, n: int) -> float:
    """The standard error of the share of ``n`` runs that are down no longer
    than ``x``."""
    if isinstance(spread, Either):
        return spread.luck(x)
    share = spread.within(x)
    return math.sqrt(share * (1 - share) / n)


def kept_down(
    rng, rbd, kind, every, of, horizon, level, n, options, worst_too=True
):
    """The least to spend by ``options``, the levers and what else is asked
    for, to keep the time down of a bad run within a limit, or (with
    ``worst_too``) the mean of the worst runs. ``every`` has each design's
    cost, how its time down is spread, and, of a cost that is counted in
    the runs, how much it differs from one to another; ``of(design)`` says
    which one a design is."""
    objective = str(rng.choice(["var", "cvar"])) if worst_too else "var"
    middle = list(every)[int(rng.integers(1, len(every)))]
    spread = every[middle][1]
    if objective == "cvar":
        limit = 1.1 * worst(spread, level)[0]
    elif spread.within(0.0) < level + 0.03:
        limit = root(lambda x: spread.within(x) - level - 0.03, 0.0, horizon)
    else:
        limit = 0.02 * horizon
    # In hours, or in what they cost.
    price = 1.0
    if options.get("measure") == "cost":
        price = rbd.downtime_cost_rate + options.get("value_rate", 0.0)
    found = rbd.least_spend_for_downtime(
        horizon,
        limit * price,
        level=level,
        objective=objective,
        mc_samples=n,
        seed=int(rng.integers(2**31)),
        **options,
    )
    said = f"{SAID}least_spend_for_downtime {kind}, "
    margin = 1.645 * math.sqrt(level * (1 - level) / n)  # of its bound
    sure = []
    for cost, down, *about in every.values():
        if objective == "var":
            most = level + margin + 5 * luck(down, limit, n)
            keeps = down.within(limit) > most
        else:
            tail, each = worst(down, level)
            keeps = tail + 6.645 * each / math.sqrt(n) < limit
        if keeps:
            sure.append((cost, *about))
    if sure:
        least, *about = min(sure)
        yield Answer(
            said + "spend",
            max(found.design.spend, least),
            least,
            standard_error=about[0] / math.sqrt(n) if about else None,
        )
    for design in found.frontier:
        cost, down, *about = every[of(design)]
        yield Answer(
            said + "spend of a design",
            design.spend,
            cost,
            standard_error=(
                max(about[0] / math.sqrt(n), 1e-9 * abs(cost))
                if about
                else None
            ),
        )
        middle_, each = down.moments
        yield Answer(
            said + "mean_hours",
            design.unplanned["mean_hours"] + design.planned["mean_hours"],
            middle_,
            standard_error=max(each / math.sqrt(n), 1e-9 * horizon),
        )
        if price != 1:
            yield Answer(
                said + "mean_cost",
                design.unplanned["mean_cost"],
                price * design.unplanned["mean_hours"],
            )
        bad = design.estimate / price
        if objective == "cvar":
            tail, each = worst(down, level)
            yield Answer(
                said + "cvar",
                bad,
                tail,
                standard_error=max(each / math.sqrt(n), 1e-9 * horizon),
            )
        elif down.within(0.0) < level - 5 * luck(down, 0.0, n):
            # (Some times down may be had by many runs, all at once.)
            ends = (down.within(bad * (1 + by)) for by in (-1e-9, 1e-9))
            yield Answer(
                said + "estimate",
                np.clip(level, *ends),
                level,
                standard_error=max(luck(down, bad, n), margin / 1.645),
            )


@drawn("the time down's distribution, every state or every test followed")
def sure_with_tests_and_crews(rng):
    """The least to spend on tests more often of a unit whose failures are
    hidden, or on more crews and copies, to keep the time down of a bad run
    within a limit, or the mean of the worst runs."""
    mean, level, n = a_mean(rng), float(rng.choice([0.8, 0.9])), 1_000
    horizon = mean * float(rng.uniform(1, 5))
    options: dict = {}
    every: Dict[Any, tuple] = {}  # what each design costs, and its time down
    if rng.random() < 0.5:
        # (No test at the end, which is outside the time.)
        ways = sorted(horizon / (m + 0.5) for m in (1, 2, 4, 9, 20))[::-1]
        price = float(rng.integers(1, 100))
        unit = {
            "reliability": steady(1 / mean).model(),
            "repairability": "instant",
            "inspection": {"interval": ways[0], "cost": price},
        }
        rbd = RepairableRBD(SHAPES["one"][1], {"a": unit})
        options["inspections"] = {"a": ways[1:]}
        first = math.floor(horizon / ways[0])
        for way in ways:
            cost = price * (math.floor(horizon / way) - first)
            every[way] = cost, Hidden(1 / mean, way, horizon)

        def of(design):
            return design.inspections["a"] or ways[0]

    else:
        names, edges, _ = SHAPES[str(rng.choice(["series", "parallel"]))]
        rates = {
            name: 1 / (mean * float(10 ** rng.uniform(-0.3, 0.3)))
            for name in names
        }
        mended = {
            name: rate / float(10 ** rng.uniform(-1, -0.2))
            for name, rate in rates.items()
        }
        rbd = RepairableRBD(
            edges,
            {name: a_component(rates[name], mended[name]) for name in names},
            repair_crews=1,
        )
        crew, copy = (float(price) for price in rng.integers(100, 1000, 2))
        options["crews"] = {"price": crew, "max": 1}
        options["redundancy"] = {"a": copy}
        options["max_units"] = {"a": 1}
        places = System(dict.fromkeys(names), edges)
        for more, copies in itertools.product((0, 1), repeat=2):
            whose = {"a": "a", "b": "b"} | ({"a2": "a"} if copies else {})
            part = Crewed(
                tuple(whose),
                tuple((rates[of_], (unit_,)) for unit_, of_ in whose.items()),
                {unit_: mended[of_] for unit_, of_ in whose.items()},
                1 + more,
            )

            def works(up, whose=whose):
                return places.works({whose[unit_] for unit_ in up})

            down = TimeDown.of(part, works, horizon)
            every[more, copies] = more * crew + copies * copy, down

        def of(design):
            return design.crews - 1, design.copies["a"]

    kind = "tests" if "inspections" in options else "crews"
    yield from kept_down(rng, rbd, kind, every, of, horizon, level, n, options)


def called_out(rates, fee: float, rate: float, t: float):
    """What a call-out crew costs by ``t``, on average and its standard
    deviation: ``fee`` each time that it comes, and ``rate`` while it is
    there, which is while both of two units, of these ``(failure, repair)``
    ``rates``, are down with one crew of their own.

    The powers of an amount that grows on the way from state to state are
    three rows of blocks of one matrix's exponential."""
    states = list(itertools.product((True, False), repeat=2))
    moves, comes = np.zeros((2, 4, 4))
    for i, state in enumerate(states):
        for j, (fails, mended) in enumerate(rates):
            then = (*state[:j], not state[j], *state[j + 1 :])
            moves[i, states.index(then)] = fails if state[j] else mended
    comes[:, 3] = moves[:, 3]
    there = np.diag([0.0, 0.0, 0.0, rate])
    moves -= np.diag(moves.sum(1))
    none = np.zeros((4, 4))
    grows = fee * comes + there
    whole = linalg.expm(
        t
        * np.block(
            [
                [moves, grows, fee**2 * comes / 2],
                [none, moves, grows],
                [none, none, moves],
            ]
        )
    )
    mean, half = whole[0, 4:8].sum(), whole[0, 8:].sum()
    return float(mean), math.sqrt(max(2 * half - mean**2, 0.0))


@drawn("the time down's distribution, every state followed")
def sure_with_a_call_out_crew(rng):
    """The least to spend on a contract for a crew that comes when a job
    waits, on a copy or on both, in hours down or in their cost."""
    mean, level, n = a_mean(rng), float(rng.choice([0.8, 0.9])), 1_000
    horizon = mean * float(rng.uniform(1, 5))
    names, edges, _ = SHAPES[str(rng.choice(["series", "parallel"]))]
    rates = {}
    for name in names:
        own = mean * float(10 ** rng.uniform(-0.3, 0.3))
        rates[name] = 1 / own, 1 / (own * float(10 ** rng.uniform(-1, -0.2)))
    fee, rate = float(rng.integers(1, 100)), float(rng.uniform(1, 9)) / mean
    contract = {"when_waiting": 1, "fee": fee, "rate": rate}
    lost = {"downtime_cost_rate": float(rng.uniform(1, 9))}
    rbd = RepairableRBD(
        edges,
        {name: a_component(*rates[name]) for name in names},
        repair_crews=1,
        **lost,
    )
    places = System(dict.fromkeys(names), edges)

    def works(up):
        return places.works(set(up))

    one = Crewed(
        tuple(names),
        tuple((rates[name][0], (name,)) for name in names),
        {name: rates[name][1] for name in names},
        1,
    )
    every = {
        False: (0.0, TimeDown.of(one, works, horizon), 0.0),
    }
    cost, about = called_out([*rates.values()], fee, rate, horizon)
    both = TimeDown(
        [*rates.values()],
        lambda state: works(n for n, up in zip(names, state) if up),
        horizon,
    )
    every[True] = cost, both, about
    options = {"call_out": contract}
    if rng.random() < 0.5:
        options |= {"measure": "cost", "value_rate": float(rng.uniform(0, 9))}
    yield from kept_down(
        rng,
        rbd,
        "call-out",
        every,
        lambda design: design.call_out is not None,
        horizon,
        level,
        n,
        options,
    )


def with_a_shelf(rng, life, mend, held: int, wait: float, t: float, plays):
    """The times down by ``t`` of a unit whose every failure takes a spare
    from a shelf that starts with ``held``: each is ordered again at once
    and is in ``wait`` later, and a repair starts once it has its spare."""
    now, down = np.zeros((2, plays))
    due = np.zeros((plays, held))  # when each spare is on the shelf
    while (now < t).any():
        fails = now + life.rvs(plays, random_state=rng)
        due = np.sort(np.column_stack([due, fails + wait]), axis=1)
        back = np.maximum(fails, due[:, 0]) + mend.rvs(plays, random_state=rng)
        due = due[:, 1:]
        down += np.minimum(back, t) - np.minimum(fails, t)
        now = back
    return down


def with_a_plan(rng, life, mend, every: float, takes: float, t: float, plays):
    """The times down by ``t`` of a unit replaced at an age, which takes a
    while, or mended when it fails before; and how many replacements each
    play began."""
    now, down, tasks = np.zeros((3, plays))
    while (now < t).any():
        fails = life.rvs(plays, random_state=rng)
        planned = fails >= every
        stops = now + np.minimum(fails, every)
        back = stops + np.where(
            planned, takes, mend.rvs(plays, random_state=rng)
        )
        down += np.minimum(back, t) - np.minimum(stops, t)
        tasks += planned & (stops < t)
        now = back
    return down, tasks


@drawn("played one event at a time, by the guide's words; simulated")
def sure_with_spares_or_a_plan(rng):
    """The least to spend on spares held, or on replacing a unit that wears
    more often, for a unit of any life."""
    mean, level, n = a_mean(rng), float(rng.choice([0.8, 0.9])), 1_000
    horizon, plays = mean * float(rng.uniform(1, 8)), 100_000
    price, lost = float(rng.integers(1, 100)), float(rng.uniform(1, 9))
    spares = rng.random() < 0.5
    shape = float(rng.uniform(0.7, 4) if spares else rng.uniform(1.5, 5))
    life = stats.weibull_min(shape, scale=mean)
    mend = stats.gamma(2, scale=mean * 10 ** rng.uniform(-2.5, -1) / 2)
    unit = {
        "reliability": surv.Weibull.from_params([mean, shape]),
        "repairability": surv.Gamma.from_params([2, 1 / mend.kwds["scale"]]),
    }
    options: dict = {}
    every: Dict[Any, tuple] = {}
    if spares:
        wait = mean * float(rng.uniform(0.1, 1.5))
        first, most = int(rng.integers(0, 2)), 3
        options["spares"] = {
            "a": {
                "price": price,
                "lead_time": wait,
                "max": most,
                "stock": first,
            }
        }
        for more in range(most + 1):
            down = with_a_shelf(
                rng, life, mend, first + more, wait, horizon, plays
            )
            every[first + more] = more * price, Seen(down, horizon)

        def of(design):
            return design.spares["a"]

    else:
        takes = float(mean * 10 ** rng.uniform(-3, -2))
        ways = [mean * by for by in (2.0, 1.0, 0.6, 0.3)]
        unit["preventive"] = {
            "interval": ways[0],
            "cost": price,
            "duration": surv.ExactEventTime.from_params([takes]),
        }
        options["intervals"] = {"a": ways[1:]}
        now = None
        for way in ways:
            down, tasks = with_a_plan(
                rng, life, mend, way, takes, horizon, plays
            )
            now = tasks if now is None else now
            more = price * (tasks.mean() - now.mean())
            about = price * (tasks.std() + now.std())
            every[way] = more, Seen(down, horizon), about * (way != ways[0])

        def of(design):
            return design.intervals["a"] or ways[0]

    rbd = RepairableRBD(SHAPES["one"][1], {"a": unit}, downtime_cost_rate=lost)
    if rng.random() < 0.5:
        options["measure"] = "cost"
    kind = "spares" if spares else "a plan"
    yield from kept_down(rng, rbd, kind, every, of, horizon, level, n, options)


@drawn("the time down's distribution, every state followed, for each model")
def sure_of_models_that_are_not(rng):
    """The least to spend on copies of a unit whose life may be any of three
    models."""
    mean, level, n = a_mean(rng), float(rng.choice([0.8, 0.9])), 1_000
    horizon = mean * float(rng.uniform(1, 2.5))
    mended = 1 / (mean * float(10 ** rng.uniform(-1, -0.2)))
    lives = 1 / (mean * np.exp(rng.uniform(-0.7, 0.7, 3)))
    draws, price = 100, float(rng.integers(100, 1000))
    every = {
        copies: (
            copies * price,
            Either(
                [
                    TimeDown([(fails, mended)] * (copies + 1), any, horizon)
                    for fails in lives
                ],
                draws,
                n,
            ),
        )
        for copies in range(3)
    }
    rbd = RepairableRBD(SHAPES["one"][1], {"a": a_component(1 / mean, mended)})
    options = {
        "redundancy": {"a": price},
        "max_units": {"a": 2},
        "uncertainty": {
            "a": {"reliability": [steady(fails).model() for fails in lives]}
        },
        "n_draws": draws,
    }
    yield from kept_down(
        rng,
        rbd,
        "uncertain lives",
        every,
        lambda design: design.copies["a"],
        horizon,
        level,
        n,
        options,
        worst_too=False,
    )


@drawn("a renewal equation, its step halved until two agree")
def when_to_run_a_system_harder(rng):
    """When to turn one unit of a system from one load to another, beside
    a second unit: what each time to turn it is worth."""
    scale, shape, by_load, model = a_way_of_running(rng)
    until = scale * float(10 ** rng.uniform(-0.3, 0.3))
    loads = np.sort(rng.uniform(0, 1.0, 2))[:: int(rng.choice([1, -1]))]
    speeds = tuple(np.exp(by_load * loads))
    price = an_amount(rng)
    earned = price / scale * float(10 ** rng.uniform(-0.5, 1))
    earns = earned * np.array([1.0, float(rng.uniform(0.5, 2))])
    rate = float(rng.uniform(0, 1)) / scale if rng.random() < 0.6 else 0.0
    beside, off = None, 0.0
    if rng.random() < 0.3:
        off = scale * float(10 ** rng.uniform(-2.5, -1))
    nodes = {
        "a": {
            "reliability": model,
            "repairability": (
                surv.ExactEventTime.from_params(off) if off else "instant"
            ),
            "replace_cost": price,
            "covariates": surv.StepSchedule.from_changepoints(
                [0.0], [[float(loads[0])]]
            ),
        }
    }
    edges = SHAPES["one"][1]
    if not off and rng.random() < 0.5:
        beside = Rates(
            {
                "b": (
                    1 / scale,
                    1 / (scale * float(10 ** rng.uniform(-2, -0.5))),
                )
            },
            {"b": (0.0, 0.0)},
            SHAPES["one"][1],
            {},
            0.0,
        )
        edges = SHAPES["series"][1]
        nodes["b"] = a_component(*beside.rates["b"])
    rbd = RepairableRBD(edges, nodes)

    def lasts(end):
        """The time that the system is up by ``end``, discounted."""
        if beside is None:
            return -math.expm1(-rate * end) / rate if rate else end
        if not end:
            return 0.0
        return beside.over(lambda t: 1 - beside.off(t)["b"], end, rate)

    @functools.cache
    def valued(switch):
        ends = np.unique([0.0, switch, until])
        run = Run(scale, shape, (0.0, switch), speeds, off, 0.0)
        cells = max(16, math.ceil(4 * until / scale))
        failures, runs = halved(
            lambda n: run.follow(ends, rate, n),
            cells,
            agree=1e-3 if off else 1e-4,
            most=7,
        )
        if off:
            early = runs[: len(ends) - 1 - (switch < until)].sum()
            late = runs.sum() - early
            earns_ = earns[0] * early + earns[1] * late
            return float(earns_ - price * failures.sum())
        up = lasts(switch)
        value = earns[0] * up + earns[1] * (lasts(until) - up)
        return float(value - price * failures.sum())

    n = 150
    found = rbd.best_switch_time(
        {"a": [[float(load)] for load in loads]},
        [float(each) for each in earns],
        until,
        discount_rate=rate,
        mc_samples=n,
        seed=int(rng.integers(2**31)),
        scan=5,
    )

    def error(samples):
        # (Their own value, which hardly varies when nothing may fail.)
        return max(
            float(np.std(samples, ddof=1)) / math.sqrt(n),
            3e-5 * earned * until,
        )

    said = f"{SAID}best_switch_time "
    for name, given, samples, switch in (
        ("never", found.never_switch_npv, found.never_switch_samples, until),
        (
            "at once",
            found.switch_at_once_npv,
            found.switch_at_once_samples,
            0.0,
        ),
        ("npv", found.npv, found.samples, found.switch_time),
    ):
        yield Answer(
            said + name,
            given,
            valued(float(switch)),
            standard_error=error(samples),
        )
    best = max(found.times, key=lambda switch: valued(float(switch)))
    apart = max(
        error(found.samples - found.never_switch_samples),
        error(found.samples - found.switch_at_once_samples),
    )
    yield Answer(
        said + "switch_time",
        valued(float(found.switch_time)),
        valued(float(best)),
        standard_error=apart,
    )


# ----------------------------------------------------------------------
# Runs, records, and what is made of the diagram
# ----------------------------------------------------------------------


@drawn(HOW)
def one_against_another(rng):
    """How much more a system is up, and costs, over a window than one that
    differs in one or two of its numbers."""
    tended = a_tended(rng)
    other = tended
    levers = [k for k in tended.levers if not k[1].endswith("interval")]
    for i in rng.choice(len(levers), min(2, len(levers)), replace=False):
        name, own = levers[i]
        value = tended.levers[levers[i]]
        most = 1 / value if own.endswith(BOUNDED) else 3.0
        value *= float(np.exp(rng.uniform(-1, min(1, math.log(most)))))
        # Those dead on arrival are some of those that ever fail.
        life = own.rpartition(".")[0]
        if own.endswith("f0"):
            fails = other.levers.get((name, life + ".lfp_p"), math.inf)
            value = value if value < fails else 0.9 * fails
        elif own.endswith("lfp_p"):
            dead = other.levers.get((name, life + ".f0"), 0.0)
            value = value if value > dead else min(1.1 * dead, (1 + dead) / 2)
        other = other.moved(levers[i], value)
    steps = int(rng.integers(2, 256))
    t = steps * tended.priced.system.step
    one, two = (each.priced.rbd() for each in (tended, other))
    first, second = (each.rates("window", steps) for each in (tended, other))
    for i, quantity in enumerate(("availability", "cost")):
        right = first[i] - second[i]
        right = right * t if i else -right
        size = (first[i] + second[i]) * (t if i else 1)
        yield Answer(
            f"{SAID}compare {quantity}",
            functools.partial(
                lambda q: one.compare(two, t, quantity=q).estimate, quantity
            ),
            right,
            size,
        )


BOUNDED = ("f0", "lfp_p", "coverage")


@drawn(HOW)
def runs_in_chunks(rng):
    """A simulation cut into chunks, put together again in any order: with
    the means worked out, and with the simulations' own."""
    tended = a_tended(rng)
    steps, rbd = int(rng.integers(32, 256)), tended.priced.rbd()
    t, seed = steps * tended.priced.system.step, int(rng.integers(2**31))
    cuts = np.unique(np.r_[0, rng.integers(1, 1000, 2), 1000])
    chunks = [
        rbd.simulate_chunk(t, int(a), int(b), seed=seed)
        for a, b in zip(cuts, cuts[1:])
    ]
    rng.shuffle(chunks)
    down, cost = tended.rates("window", steps)
    system = tended.priced.system
    at = system.chain().follow([steps], system.step, system.schedule(steps))
    outages = at.count("failures")[0] + at.count("planned outages")[0]
    said = f"{SAID}availability_from_chunks "
    whole = rbd.availability_from_chunks(chunks)
    yield Answer(said + "n_simulations", whole.n_simulations, 1000)
    own = rbd.availability_from_chunks(
        chunks, control_variate=False, conditional=False
    )
    for how, found in (("", whole), ("their own", own)):
        if how == "" or often(1000 * outages):
            yield estimated(
                f"{said}{how} mean_availability".replace("  ", " "),
                found.mean_availability_interval(),
                1 - down,
            )
        yield estimated(
            f"{said}{how} cost".replace("  ", " "),
            found.cost.mean_interval(),
            cost * t,
        )


@drawn("each outage of the record charged by hand, and closed forms ahead")
def a_plan_and_its_record(rng):
    """What a plan was expected to earn and spend by now, what its record
    of outages says it did, and what is left of it is worth from here."""
    system = of_rates(rng, 3)
    names = list(system.rates)
    now = 1 / min(r for r, _ in system.rates.values())
    now *= float(rng.uniform(0.2, 3))
    horizon = now * float(rng.uniform(1.1, 4))
    logs, down = {}, []
    for name in names:
        many = int(rng.integers(0, 4))
        ends = np.sort(rng.uniform(0, now, 2 * many))
        outages = [(float(a), float(b)) for a, b in ends.reshape(-1, 2)]
        if rng.random() < 0.4:
            # Down now, for as long as a repair may well take.
            start = outages[-1][1] if outages else 0.0
            start = max(start, now - 5 / system.rates[name][1])
            outages.append((float(rng.uniform(start, now)), now))
            down.append(name)
        logs[name] = outages
    # At times two of them fail at one instant.
    if len(names) > 1 and logs[names[0]]:
        logs[names[1]] = [
            (start, end) for start, end in logs[names[0]][:1] if end < now
        ]
        down = [name for name in down if name != names[1]]
    bought = {name: an_amount(rng) for name in names}
    nodes = {
        name: a_component(
            *system.rates[name],
            repair_cost=system.prices[name][0],
            downtime_cost=system.prices[name][1],
            acquisition_cost=bought[name],
        )
        for name in names
    }
    nodes |= {vote: PerfectReliability for vote in system.votes}
    rbd = RepairableRBD(
        system.edges, nodes, k=system.votes, downtime_cost_rate=system.lost
    )
    rate = system.discount

    def span(a, b):
        if not rate:
            return b - a
        return (math.exp(-rate * a) - math.exp(-rate * b)) / rate

    marks = sorted(
        {0.0, now, *(x for log in logs.values() for o in log for x in o)}
    )
    earned = spent = 0.0
    for a, b in zip(marks, marks[1:]):
        middle = (a + b) / 2
        up = {
            name
            for name, log in logs.items()
            if not any(start < middle < end for start, end in log)
        }
        if system.plant.places.works(up):
            earned += system.earned * span(a, b)
        else:
            spent += system.lost * span(a, b)
        spent += sum(
            system.prices[name][1] * span(a, b)
            for name in names
            if name not in up
        )
    for name, log in logs.items():
        for start, _ in log:
            spent += system.prices[name][0] * math.exp(-rate * start)
    before = system.value("expected_npv", now)
    ahead = replace(system, failed=tuple(down))
    later = math.exp(-rate * now)
    rest = later * ahead.value("expected_npv", horizon - now)
    whole = system.value("expected_npv", horizon)
    paid = sum(bought.values())
    found = functools.cache(
        lambda: rbd.plan_vs_actual(
            {n: Timeline.from_outages(log, now) for n, log in logs.items()},
            now,
            horizon,
            discount_rate=rate,
            value_rate=system.earned,
        )
    )
    about = system.turnover(horizon) + earned + spent + paid
    so_far = system.turnover(now)
    for name, right, size in (
        ("expected_so_far", before, so_far),
        ("actual_so_far", earned - spent, earned + spent),
        (
            "variance_so_far",
            earned - spent - before,
            earned + spent + so_far,
        ),
        ("as_planned_so_far", -paid, paid),
        ("rest_npv", rest, later * ahead.turnover(horizon - now)),
        ("plan_npv", whole - paid, about),
        ("plan_rest_npv", whole - before, about),
        ("revalued_npv", earned - spent - paid + rest, about),
        ("change", earned - spent + rest - whole, about),
    ):
        yield Answer(
            f"{SAID}plan_vs_actual {name}",
            functools.partial(lambda name: getattr(found(), name), name),
            right,
            size,
        )


class Tabled:
    """A diagram whose importance measures are read from the one table of
    them all."""

    def __init__(self, diagram):
        self.diagram = diagram

    def __getattr__(self, name):
        return getattr(self.diagram, name)

    def rbd(self):
        rbd = self.diagram.rbd()
        known: dict = {}

        class Table:
            def __getattr__(self, name):
                def measure(**given):
                    # (An array has no hash, and the last asked is as good.)
                    key = tuple(sorted(given))
                    if key not in known:
                        known[key] = rbd.importances(**given)
                    if name in known[key].refused:
                        raise NotImplementedError(known[key].refused[name])
                    return known[key].measures[name]

                return measure

        return Table()


@drawn(HOW + "; each measure from its definition")
def all_measures_at_once(rng):
    """The table of every importance measure, in the long run and at times
    from new."""
    kind = str(rng.choice(["alone", "crews", "causes"]))
    if kind == "crews":
        diagram = crewed(rng, 3)
    elif kind == "causes":
        diagram = with_common_causes(rng, 3)
    else:
        diagram = of_independent_units(rng, 4)
    times = drawn_times(rng, 20_000, diagram.step)[2:]
    for when, at in ((None, ()), ("x", times)):
        for answer in importances(Tabled(diagram), when, at):
            name, _, more = answer.result.partition(" ")
            if more and more != when:
                continue  # The table has each measure as it is by default.
            name = name.removeprefix(SAID)
            if name == "improvement_potential":
                # One that comes to nothing is the rounding of two chains.
                answer = replace(answer, size=answer.size + 1e-8)
            yield replace(answer, result=f"{SAID}importances {name}")


@drawn("every state counted")
def what_a_diagram_makes_of_chances(rng):
    """The chance that each way through works whole, how much the system
    carries, and the jobs its crews may have."""
    names, edges, votes = a_shape(rng, 1, 5)
    p = {name: float(1 - 10 ** rng.uniform(-6, -0.1)) for name in names}
    parts = [Alone(name, a_plain_unit(rng)) for name in names]
    capacity = {
        n: float(rng.integers(1, 6)) for n in names if rng.random() < 0.8
    }
    capacity[names[0]] = float(rng.integers(1, 6))
    diagram = Diagram(parts, edges, votes, capacity=capacity)
    rbd = diagram.rbd()
    ways = [
        set(some)
        for size in range(1, len(names) + 1)
        for some in itertools.combinations(names, size)
        if diagram.works(some)
    ]
    least = [way for way in ways if not any(less < way for less in ways)]
    yield Answer(
        f"{SAID}path_set_probabilities",
        lambda: np.sort(rbd.path_set_probabilities(p)),
        sorted(math.prod(p[name] for name in way) for way in least),
    )
    carried: Dict[float, float] = {}
    for state in itertools.product((True, False), repeat=len(names)):
        chance = math.prod(
            p[n] if up else 1 - p[n] for n, up in zip(names, state)
        )
        each = [unit_state(part, up) for part, up in zip(parts, state)]
        for most, share in diagram.carried(tuple(each)).items():
            carried[most] = carried.get(most, 0.0) + chance * share
    levels = sorted(carried)

    def said():
        found = rbd.system_capacity(p)
        given = dict(zip(map(float, found.levels), found.probabilities))
        assert set(given) <= set(levels), given
        return [given.get(level, 0.0) for level in levels]

    yield Answer(
        f"{SAID}system_capacity", said, [carried[level] for level in levels]
    )
    spares = int(rng.integers(2, 5))
    nodes: dict = {
        name: a_component(0.01, 0.5)
        | ({"standby": {"units": spares}} if name == names[0] else {})
        for name in names
    }
    nodes |= {vote: PerfectReliability for vote in votes}
    staffed = RepairableRBD(edges, nodes, k=votes, repair_crews=1)
    right = {(names[0], unit) for unit in range(spares)}
    right |= {(name, None) for name in names[1:]}

    def jobs():
        found = [(job.node, job.unit) for job in staffed.crew_jobs()]
        return [len(found), len(right & set(found))]

    yield Answer(f"{SAID}crew_jobs", jobs, [len(right)] * 2)


def unit_state(part: Alone, up: bool):
    """A state of a unit of constant rates: up, or in a repair."""
    states = part.begins() if up else replace(part, failed=True).begins()
    return states[0][1]
