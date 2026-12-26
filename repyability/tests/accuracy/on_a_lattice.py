"""Units replaced at an age whose times are of any kind, on a lattice.

Every fixed time (the age, a repair that always takes as long, when the first
replacement is due) and every time asked about is a whole number of steps. A
time that varies is put on the steps: what of it falls between two goes to
both, so that its mean is kept. The units put in at each step are then the
sum of those put in before, each by the chance that its turn is over, and
are found at once by a Fourier transform. The step is halved three times, and
the answers taken on to where the steps are leading.

``test_on_a_lattice.py`` holds it to closed forms.
"""

import functools
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import surpyval as surv
from scipy.fft import irfft, next_fast_len, rfft

from repyability import NodeState, RepairableRBD
from repyability.tests.accuracy.lives import Life, weibull
from repyability.tests.accuracy.standard import Answer, drawn

HOW = "the units put in at each step of a lattice, ever finer (on_a_lattice)"
_X, _W = np.polynomial.legendre.leggauss(6)
#: What is worked out: down just after each time; and before it, the time
#: down, that in planned replacements, the failures and the replacements.
VALUES = ("down", "downtime", "planned downtime", "failures", "preventive")


def _transformed(n: int) -> tuple:
    """A transform of ``n`` terms and its inverse, each term weighed ever
    less, so that what wraps around is next to none."""
    size, less = next_fast_len(2 * n, True), np.exp(-12.0 / n * np.arange(n))
    return (
        lambda a: rfft(a * less, size),
        lambda a: irfft(a, size)[:n] / less,
    )


def _times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The sums of ``a[i] b[j]`` over each ``i + j``."""
    there, back = _transformed(len(a))
    return back(there(a) * there(b))


def _put_in(first: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """All those put in: the ``first``, and one as each ``turn`` is over."""
    there, back = _transformed(len(first))
    return back(there(first) / (1.0 - there(turn)))


def _means(f: Callable, n: int, h: float) -> np.ndarray:
    """The mean of ``f`` over each of ``n`` steps."""
    at = h * (np.arange(n)[:, None] + (1.0 + _X) / 2.0)
    return f(at) @ (_W / 2.0)


@dataclass(frozen=True)
class Time:
    """How long a repair or a replacement takes: always ``fixed``, or a time
    that varies as ``life`` does. ``since`` is how much of it is over."""

    fixed: float = 0.0
    life: Optional[Life] = None
    since: float = 0.0

    def model(self) -> Any:
        """What RePyability is given."""
        if self.life is not None:
            return self.life.model()
        if not self.fixed:
            return "instant"
        return surv.ExactEventTime.from_params([self.fixed])

    def over(self, t) -> np.ndarray:
        """The chance that it is over by ``t`` from now."""
        assert self.life is not None
        gone = self.life.failed(self.since)
        return (self.life.failed(t + self.since) - gone) / (1.0 - gone)

    def on(self, n: int, h: float) -> Tuple[np.ndarray, ...]:
        """The chance that it is over at each step, that it is not yet, and
        how much of it there has been by then, on average."""
        t = h * np.arange(n + 1)
        if self.life is None:
            left = self.fixed - self.since
            ends = np.arange(n) == round(left / h)
            return (
                ends * 1.0,
                (t[:n] < left - h / 2) * 1.0,
                np.minimum(t[:n], left),
            )
        by, mean = self.over(t), _means(self.over, n, h)
        ends = np.append(by[0] + mean[0], np.diff(mean))
        lasted = np.append(0.0, np.cumsum(h * (1.0 - mean)))
        return ends - by[0] * (np.arange(n) == 0), 1.0 - by[:n], lasted[:n]


@dataclass(frozen=True)
class Exact:
    """A life that is over at the age ``ends``."""

    ends: float

    def model(self):
        """The surpyval model of this life."""
        return surv.ExactEventTime.from_params([self.ends])

    def failed(self, t) -> np.ndarray:
        """The chance of having failed by age ``t``."""
        return np.where(np.asarray(t) >= self.ends, 1.0, 0.0)


class _Unit:
    """A unit that is followed ``on`` a lattice of so many steps, each so
    long."""

    start: Optional[tuple]
    on: Callable

    @property
    def state(self) -> Optional[dict]:
        """How it starts, as RePyability is told."""
        if self.start is None:
            return None
        kind, since = self.start[:2]
        if kind == "up":
            return {"a": NodeState(age=since)}
        down = NodeState(
            alive=False, down_for=since, maintenance=kind != "repair"
        )
        return {"a": down}

    def values(self, t: np.ndarray, step: float) -> Dict[str, tuple]:
        """``VALUES`` at each time ``t``, and which have settled: the last two
        steps lead to the same, and it is more than the transform's rounding.
        """
        found = []
        for h in step / 2.0 ** np.arange(4):
            at = np.round(t / h).astype(int)
            found.append(self.on(h, int(at.max()) + 2).values[:, at])
        once = [2.0 * b - a for a, b in zip(found, found[1:])]
        before, last = [(4.0 * b - a) / 3.0 for a, b in zip(once, once[1:])]
        settled = np.abs(last - before) <= 1e-4 * np.abs(last)
        settled &= last > 1e-7
        return dict(zip(VALUES, zip(last, settled)))


@dataclass(frozen=True)
class Kept(_Unit):
    """A unit of ``life`` replaced at the age ``at`` (``inf``: never), in a
    time ``takes``, and repaired in ``repair``. ``start`` is None if it is
    new at 0, or ``("up", its age, when its replacement is due)``, or
    ``(kind, how long it has been down)``, ``kind`` ``"repair"`` or
    ``"replacement"``. From ``upgrade``, ``(when, the life)``, units have
    another life, and the one up then is replaced, or stays until it fails or
    comes to its age if not ``swapped``."""

    life: Union[Life, Exact]
    at: float
    repair: Time
    takes: Time
    start: Optional[tuple] = None
    upgrade: Optional[Tuple[float, Union[Life, Exact]]] = None
    swapped: bool = True

    def diagram(self) -> RepairableRBD:
        spec: Dict[str, Any] = {
            "reliability": self.life.model(),
            "repairability": self.repair.model(),
        }
        if self.at < np.inf:
            spec["preventive"] = {
                "interval": self.at,
                "duration": self.takes.model(),
            }
        if self.upgrade:
            when, life = self.upgrade
            spec["upgrade"] = {
                "at": when,
                "reliability": life.model(),
                "replace_in_service": self.swapped,
            }
        return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})

    @property
    def state(self) -> Optional[dict]:
        if self.start is None or self.start[0] != "up":
            return super().state
        _, since, due = self.start
        moved = due != self.at - since  # (never, if that is not)
        return {"a": NodeState(age=since, due_in=due if moved else None)}

    def on(self, h: float, n: int) -> "_Lattice":
        return _Lattice(self, h, n)


@dataclass(frozen=True)
class OnDates(_Unit):
    """A unit of ``life`` replaced, in a time ``takes``, on each of its
    ``dates`` that it is up at: every so long, or at each of some times. If
    every so long, on condition: that it is ``older`` or as old then. It is
    repaired in ``repair``, and starts as a ``Kept`` one does (``("up", its
    age)``)."""

    life: Life
    dates: Union[float, Tuple[float, ...]]
    takes: Time = Time()
    repair: Time = Time()
    older: float = 0.0
    start: Optional[tuple] = None

    def diagram(self) -> RepairableRBD:
        planned: Dict[str, Any] = {"duration": self.takes.model()}
        if isinstance(self.dates, tuple):
            planned["replace_at"] = list(self.dates)
        else:
            planned["interval"] = self.dates
            planned["policy"] = "block"
            if self.older:
                planned["policy"] = "condition"
                planned["threshold"] = self.threshold
        spec = {
            "reliability": self.life.model(),
            "repairability": self.repair.model(),
            "preventive": planned,
        }
        return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})

    @property
    def threshold(self) -> float:
        """The chance that one of the age ``older`` fails by the next date."""
        now, then = self.life.failed(self.older + np.array([0, self.dates]))
        # (One as old, but for rounding, is replaced.)
        return float((then - now) / (1.0 - now)) * (1.0 - 1e-9)

    def on(self, h: float, n: int) -> "_Lattice":
        return _OnDates(self, h, n)


class _Lattice:
    """A ``Kept`` unit on ``n`` steps of ``h``."""

    def __init__(self, unit: Kept, h: float, n: int):
        life, start = unit.life, unit.start
        due = start[2] if start and start[0] == "up" else 0.0
        first, ends, begun = self.begin(unit, h, n, due)
        late = np.arange(n) * h
        new = _put_in(first, self.over(self.ends(life.failed, unit.at)[0]))
        if unit.upgrade is None:
            self.values = begun + self.follows(new, life, unit.at)
            return
        when, better = unit.upgrade
        before = late < when - h / 2
        old = new * before
        of_old, _ = self.ends(life.failed, unit.at)
        ends = ends + np.array([_times(old, each) for each in of_old])
        if not unit.swapped:
            back = self.over(ends)
            if start and start[0] != "up":
                back = back + first
            ends, _ = self.ends(better.failed, unit.at)
            new = _put_in(back * ~before, self.over(ends))
            self.values = begun + self.follows(old, life, unit.at)
            self.values = self.values + self.follows(new, better, unit.at)
            return
        ends = ends * before
        after = self.told(ends)
        if start and start[0] != "up":
            after = after + begun
        now = (np.arange(n) == round(when / h)) * 1.0
        # (One back at the time itself was still down as it fell due.)
        just_before = round(when / h)
        back = self.over(ends) + (first if start and start[0] != "up" else 0)
        up = 1.0 - after[0, just_before] - back[just_before]
        swapped = np.array([0 * now, up * now])
        after = after + self.told(swapped)
        first = back * ~before + self.over(swapped)
        new = _put_in(first, self.over(self.ends(better.failed, unit.at)[0]))
        whole = begun + self.follows(old, life, unit.at)
        self.values = np.where(before, whole, after)
        self.values = self.values + self.follows(new, better, unit.at)

    def begin(self, unit: Any, h: float, n: int, due: float) -> tuple:
        """When the first unit is put in after 0, or at it if new; and, of one
        up at first, whose replacement is ``due``, or down, when it fails and
        is replaced and the ``VALUES`` that follow."""
        self.h, self.n = h, n
        self.repair, self.takes = unit.repair.on(n, h), unit.takes.on(n, h)
        self.fixed = unit.repair.fixed if unit.repair.life is None else None
        none, start = np.zeros((2, n)), unit.start
        if not start:
            return np.eye(1, n)[0], none, np.zeros((5, n))
        if start[0] != "up":
            time = unit.repair if start[0] == "repair" else unit.takes
            first, down, lasted = replace(time, since=start[1]).on(n, h)
            planned = lasted * (start[0] != "repair")
            zero = np.zeros(n)
            return first, none, np.array([down, lasted, planned, zero, zero])
        failed, age = unit.life.failed, start[1]
        gone = failed(age) if age else 0.0
        ends, begun = self.ends(
            lambda t: (failed(age + t) - gone) / (1.0 - gone), due
        )
        return self.over(ends), ends, begun

    def ends(self, by: Callable, due: float) -> tuple:
        """When a unit that has failed ``by`` each age, and is replaced at
        ``due``, fails and is replaced; and the ``VALUES`` that follow."""
        n, h = self.n, self.h
        stop = int(min(np.round(due / h), n))
        t = h * np.arange(n + 1)
        failed, mean = by(t), _means(by, n, h)
        dead, sooner = float(failed[0]), np.arange(n) < stop
        fails, rest = np.zeros((2, n + 1))
        fails[1:] += (failed[1:] - mean) * sooner
        fails[:-1] += (mean - failed[:-1]) * sooner
        fails[0] += dead
        left = 1.0 - failed[stop]
        if stop < n:
            rest[stop] = left
        ends = np.array([fails[:-1], rest[:-1]])
        # Those that fail within a step, at the mean of its two ends.
        each = np.diff(failed) * sooner
        until = np.minimum(np.arange(n), stop)
        _, down, lasted = self.repair
        repairs = []
        for since in (down, lasted):
            found = _times(each, since)
            found = found - each * since[0] + np.append(0.0, found[:-1])
            repairs.append(0.5 * found + dead * since)
        if self.fixed is not None:
            back = np.arange(n) - round(self.fixed / h)
            backs = np.where(back < 0, 0.0, failed[np.minimum(back, stop)])
            repairs[0] = failed[until] - backs
        _, down, lasted = self.takes
        planned = [
            left * np.append(np.zeros(stop), x)[:n] for x in (down, lasted)
        ]
        # (Those that fail at the time itself are not before it.)
        before = by(t[until] * (1.0 - 1e-12)) * (np.arange(n) > 0)
        return ends, np.array(
            [
                repairs[0] + planned[0],
                repairs[1] + planned[1],
                planned[1],
                before,
                left * (np.arange(n) > stop),
            ]
        )

    def over(self, ends: np.ndarray) -> np.ndarray:
        """When the repairs and replacements that start at ``ends`` are."""
        return _times(ends[0], self.repair[0]) + _times(ends[1], self.takes[0])

    def told(self, ends: np.ndarray) -> np.ndarray:
        """The ``VALUES`` of the failures and replacements at ``ends``."""
        fails, rest = ends
        planned = _times(rest, self.takes[2])
        counts = np.cumsum(ends, axis=1) - ends
        return np.array(
            [
                _times(fails, self.repair[1]) + _times(rest, self.takes[1]),
                _times(fails, self.repair[2]) + planned,
                planned,
                *counts,
            ]
        )

    def follows(self, new: np.ndarray, life, at: float) -> np.ndarray:
        """The ``VALUES`` of the units put in, ``new`` of them at each step."""
        _, values = self.ends(life.failed, at)
        return np.array([_times(new, each) for each in values])


class _OnDates(_Lattice):
    """An ``OnDates`` unit on ``n`` steps of ``h``."""

    def __init__(self, unit: OnDates, h: float, n: int):
        dates, steps = unit.dates, np.arange(n)
        if not isinstance(dates, tuple):
            dates = dates * np.arange(1, int(n * h / dates) + 2)
        dates = np.round(np.array(dates) / h).astype(int)
        old, age = round(unit.older / h), 0
        if unit.start and unit.start[0] == "up":
            age = round(unit.start[1] / h)
        due = np.append(dates[dates + age >= old], np.inf)[0]
        first, _, begun = self.begin(unit, h, n, float(due * h))
        t = h * np.arange(n + 1)
        failed, mean = unit.life.failed(t), _means(unit.life.failed, n, h)
        # Of those that fail within a step, how many do at each of its ends.
        early, later = mean - failed[:-1], np.append(0, failed[1:] - mean)[:n]
        early[0] += failed[0]
        turn = _times(early + later, self.repair[0])
        ends, since = np.zeros((2, n)), 0
        for date in np.append(dates[dates < n], n + old).tolist():
            # Those put in from ``since`` on and before ``until`` are the ones
            # that are replaced on this date, unless they have failed by then.
            until = min(date - old + (old > 0), n)
            if until <= since:
                continue
            inside = (steps >= since) & (steps < until)
            units = _put_in(first * inside, turn) * inside
            fails = _times(units, early) * (steps < date)
            fails = fails + _times(units, later) * (steps <= date)
            left = np.zeros(n)
            if date < n:
                left[date] = units[:date] @ (1.0 - failed[date:0:-1])
            now = np.array([fails, left])
            ends, since = ends + now, until
            first = first + self.over(now) * (steps >= until)
        self.values = begun + self.told(ends)


def compared(unit: _Unit, t: np.ndarray, step: float):
    """What a diagram of the ``unit`` says of the times ``t``, beside it on
    the lattice where that has settled."""
    right, rbd, state = unit.values(t, step), unit.diagram(), unit.state
    value, seen = right["down"]
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda on=seen: rbd.point_unavailability(t, state=state)[on],
        value[seen],
    )

    @functools.cache
    def events():
        return rbd.expected_events(t, state=state)

    def told(field: str, on: np.ndarray) -> np.ndarray:
        found = getattr(events(), field)
        if found is None:
            # (The warning that it is came with the first field asked for.)
            raise NotImplementedError(f"{field} is left out, with a warning")
        return found["a"][on]

    for field, name in (
        ("node_downtime", "downtime"),
        ("node_planned_downtime", "planned downtime"),
        ("node_failures", "failures"),
        ("node_preventive", "preventive"),
    ):
        value, seen = right[name]
        yield Answer(
            f"RepairableRBD.expected_events {field}",
            lambda f=field, on=seen: told(f, on),
            value[seen],
            whole=t[seen] if field.endswith("downtime") else 1.0,
        )


def a_time(rng, mean: int) -> Time:
    """A repair or replacement time of about ``mean``, a whole number, some
    never shorter than so many whole ones."""
    kinds = ["none", "fixed", "steady", "wears", "lognormal", "at least"]
    kind = rng.choice(kinds)
    if kind == "none":
        return Time()
    if kind == "fixed":
        return Time(float(mean))
    if kind == "lognormal":
        spread = float(rng.uniform(0.2, 1.0))
        first = float(np.log(mean) - spread**2 / 2)
        return Time(life=Life(((1.0, "lognormal", first, spread),)))
    shape = 1.0 if kind == "steady" else float(rng.uniform(1.3, 5))
    least = float(rng.integers(1, mean)) if kind == "at least" else 0.0
    return Time(life=weibull(float(mean) - least, shape, offset=least))


def a_unit(rng) -> Kept:
    """A unit of a mean life of about 1,000 h, some dead on arrival, some
    guaranteed for a time, of a repair and a replacement of any kind."""
    dead = float(rng.choice([0.0, 1e-4, 0.02, 0.4]))
    offset = float(rng.choice([0, 0, rng.integers(50, 500)]))
    shape = float(rng.uniform(1.0, 5.0))
    life = weibull(1000.0, shape, offset=offset, dead=dead)
    at = float(rng.integers(100, 1200))
    repair = a_time(rng, int(rng.choice([4, 20, rng.integers(5, 400)])))
    return Kept(life, at, repair, a_time(rng, int(rng.integers(4, 60))))


@drawn(HOW)
def with_a_replacement_moved(rng):
    """A unit new, or up at an age and its replacement due as any other's, or
    sooner, or put off past the age (which those put in once it has failed
    are not): some may be dead on arrival, or guaranteed for a time."""
    unit = a_unit(rng)
    if rng.random() < 0.8:
        age = float(rng.integers(1, int(unit.at)))
        moved = float(rng.integers(1, int(3 * unit.at)))
        due = moved if rng.random() < 0.8 else unit.at - age
        unit = replace(unit, start=("up", age, due))
    until = unit.start[2] if unit.start else unit.at
    ages = float(rng.choice([2.5, 2.5, 15.0]))
    end = int(max(ages * unit.at, until + 0.5 * unit.at))
    t = np.append(rng.integers(1, end, 12), [until, end])
    yield from compared(unit, np.unique(t).astype(float), 1.0)


@drawn(HOW)
def kept_through_an_upgrade(rng):
    """A unit upgraded at a time, the one up then left in until it fails or
    comes to its age: soon after either, when the new ones are first in, and
    as those come to their age."""
    unit = a_unit(rng)
    if rng.random() < 0.5:
        age = float(rng.integers(1, int(unit.at)))
        unit = replace(unit, start=("up", age, unit.at - age))
    when = float(rng.integers(10, int(1.5 * unit.at) + 20))
    better = weibull(1500.0, float(rng.uniform(1.0, 4.0)))
    unit = replace(unit, upgrade=(when, better), swapped=False)
    due = unit.start[2] if unit.start else unit.at
    turn = unit.at + (unit.takes.fixed or 30.0)
    due += turn * np.ceil(max(when - due, 0.0) / turn)
    end = int(due + 1.5 * turn)
    near = np.array([when, when, due, due, due + turn])
    t = near + rng.integers(1, 40, 5) * [1, 1, -1, 1, 1]
    t = np.append(t, [when, due, due + 1, *rng.integers(1, end, 4)])
    yield from compared(unit, np.unique(t[t > 0]).astype(float), 1.0)


@drawn(HOW)
def upgraded_at_an_instant(rng):
    """A unit upgraded at a time, at times just as it is back from a repair
    or a replacement of a known length (it was down as the upgrade fell due,
    and is not replaced again): then, and as the new units come to their age
    and are back from their replacement."""
    unit = a_unit(rng)
    lasts = float(rng.integers(5, 60))
    if rng.random() < 0.6:
        unit = replace(unit, takes=Time(lasts))
    when = float(rng.integers(10, int(1.5 * unit.at) + 20))
    if rng.random() < 0.5:
        since = float(rng.integers(0, int(lasts)))
        kind = str(rng.choice(["repair", "replacement"]))
        unit = replace(unit, start=(kind, since))
        if kind == "repair":
            unit = replace(unit, repair=Time(lasts))
        else:
            unit = replace(unit, takes=Time(lasts))
        if rng.random() < 0.6:
            when = lasts - since
    elif unit.takes.fixed and rng.random() < 0.6:
        when = unit.at + unit.takes.fixed
    better = weibull(1500.0, float(rng.uniform(1.0, 4.0)))
    unit = replace(unit, upgrade=(when, better))
    known = when + unit.takes.fixed
    t = np.array([when, known, known + unit.at])
    t = np.append(t, [t[2] + unit.takes.fixed, when + 1, t[2] + 90])
    t = np.append(t, rng.integers(1, int(t.max()), 5))
    yield from compared(unit, np.unique(t).astype(float), 1.0)


@drawn(HOW)
def put_in_late_and_guaranteed(rng):
    """A unit that no task replaces, of a life guaranteed for a time, or over
    at one: put in late, as a repair of any kind takes, as it is down at first
    or may be dead on arrival (if guaranteed), or as those after it are. Its
    values just after the first could fail, and as long again after."""
    lasts = float(rng.integers(300, 1500))
    dead = float(rng.choice([0.0, 0.0, 1e-3, rng.uniform(0.01, 0.5)]))
    life: Union[Life, Exact] = Exact(lasts)
    if rng.random() < 0.6:
        wears = float(rng.uniform(1.0, 4.0))
        life = weibull(1000.0, wears, offset=lasts, dead=dead)
    repair = Time()
    while repair == Time():
        repair = a_time(rng, int(rng.choice([10, 30, rng.integers(10, 300)])))
    unit, since = Kept(life, np.inf, repair, Time()), 0.0
    if rng.random() < 0.7:
        gone = float(rng.integers(0, 10))
        unit = replace(unit, start=("repair", gone))
    elif rng.random() < 0.5:
        since = float(rng.integers(1, int(lasts)))
        unit = replace(unit, start=("up", since, np.inf))
    soon = np.append([0, 1, 2, 5], rng.integers(5, 200, 4))
    t = np.add.outer([lasts - since, 2 * lasts - since], soon).ravel()
    yield from compared(unit, np.unique(t).astype(float), 1.0)


@drawn(HOW)
def put_in_by_a_replacement_and_guaranteed(rng):
    """A unit of a life guaranteed for a time, replaced at an age in a time
    that varies, and repaired in one that does too, mostly far sooner: from
    minutes after those that the first replacement put in can fail, and those
    the next did, on; and, half the time, long after, asked for with them."""
    sure = float(rng.integers(10, 200))
    dead = float(rng.choice([0.0, 0.0, 1e-3, rng.uniform(0.01, 0.3)]))
    shape = float(rng.choice([rng.uniform(0.5, 1.0), rng.uniform(1.0, 3.0)]))
    life = weibull(1000.0, shape, offset=sure, dead=dead)
    # (Many of a time that starts at a rate are over soon after it starts.)
    steady = rng.random(2) < 0.7
    mends, takes = (
        Time(life=weibull(mean, 1.0 if even else float(rng.uniform(0.6, 3))))
        for mean, even in zip(
            [float(rng.choice([0.2, 1.0, 6.0])), float(rng.integers(1, 80))],
            steady,
        )
    )
    unit = Kept(life, sure + float(rng.integers(50, 400)), mends, takes)
    soon = np.array([0.125, 0.5, 2.0, float(rng.integers(3, 40))])
    t = np.add.outer(np.array([1.0, 2.0]) * unit.at + sure, soon).ravel()
    if rng.random() < 0.5:
        t = np.append(t, float(rng.integers(3, 7)) * unit.at)
    yield from compared(unit, np.unique(t), 1 / 32)


@drawn(HOW)
def a_life_that_is_known(rng):
    """A unit of a life that is over at one age, new, up at an age, or down
    at first for a repair or for a task (that is next due once it has failed):
    its values about when each of the first units fails, and is back."""
    lasts = float(rng.integers(100, 1000))
    unit = Kept(Exact(lasts), np.inf, Time(), Time())
    while unit.repair == Time():
        unit = replace(unit, repair=a_time(rng, int(rng.integers(5, 200))))
    kind, since = str(rng.choice(["new", "up", "repair", "replacement"])), 0.0
    if kind == "up":
        since = float(rng.integers(1, int(lasts)))
        unit = replace(unit, start=("up", since, np.inf))
    elif kind != "new":
        unit = replace(unit, start=(kind, float(rng.integers(0, 5))))
    if kind == "replacement":
        # (Never done but at 0: each fails before it is due.)
        due = lasts + float(rng.integers(1, 500))
        while unit.takes == Time():
            takes = a_time(rng, int(rng.integers(10, 100)))
            unit = replace(unit, at=due, takes=takes)
    fails = np.arange(1, 4) * lasts - since
    t = np.append(fails + 1, fails + rng.integers(5, 200, 3))
    t = np.append(t, rng.integers(1, int(3.5 * lasts), 5))
    yield from compared(unit, np.unique(t).astype(float), 1.0)


@drawn(HOW)
def replaced_on_dates(rng):
    """A unit replaced on dates, a period apart or given, or on condition:
    some are dead on arrival, where repairs take no time. Just after a date,
    as its replacement is over, and at others between them."""
    unit, every = a_unit(rng), float(rng.integers(50, 700))
    dead = float(rng.choice([1e-6, 1e-3, *rng.uniform(0.01, 0.5, 3)]))
    kept = OnDates(replace(unit.life, dead=dead), every, unit.takes)
    if rng.random() < 0.2:
        life = replace(unit.life, dead=0.0)
        kept = replace(kept, life=life, repair=unit.repair)
    kind, dates = rng.random(), every * np.arange(1.0, 6.0)
    if kind < 0.25:
        dates = np.cumsum(rng.integers(20, 700, 5)).astype(float)
        kept = replace(kept, dates=tuple(dates.tolist()))
    elif kind < 0.6:
        older = float(kept.life.offset + rng.integers(1, int(2 * every)))
        kept = replace(kept, older=older)
    if rng.random() < 0.3:
        kept = replace(kept, start=("up", float(rng.integers(1, 900))))
    elif kept.takes != Time() and rng.random() < 0.3:
        gone = float(rng.integers(0, int(kept.takes.fixed or 9.0)))
        kept = replace(kept, start=("replacement", gone))
    over = kept.takes.fixed or 10.0
    t = np.concatenate([dates, dates + over, dates + rng.integers(1, 40, 5)])
    t = np.append(t, rng.integers(1, int(dates[-1]), 5))
    t = np.unique(t[t <= dates[-1] + 40]).astype(float)
    yield from compared(kept, t, 1.0)
