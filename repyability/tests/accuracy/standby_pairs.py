"""Repaired pairs of units, one working and one standing by, against the
chain of their states, its rules written from the guide's words ("Standby
groups", in "Repairable systems")."""

import functools
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Dict, Hashable, List, Tuple

import numpy as np
import surpyval as surv

from repyability import RepairableRBD
from repyability.tests.accuracy import waves
from repyability.tests.accuracy.any_life import a_life, a_shape
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.lives import drawn_again
from repyability.tests.accuracy.repairable import TAKES, a_time
from repyability.tests.accuracy.standard import RANGE, Answer, drawn, within
from repyability.tests.accuracy.systems import Stages
from repyability.tests.accuracy.transform import Repaired, Shape, agreed

HOW = "every state followed (chain.Chain), its rules from the guide"

ON, SPARE, REPAIR, QUEUE = "on", "spare", "repair", "waits for the crew"
#: In a repair that takes no time: over once what fails at the same instant
#: has failed.
MENDED = "repair", "over at once"
#: What is left out of the ways an instant may go on, each time by a unit
#: dead on arrival whose repair takes no time.
LEAST = 1e-18
#: A unit: what it does, and the stage its life or repair is at. A cold
#: spare's life has not begun (its stage None).
One = Tuple[str, Hashable]
#: ``(chance or rate, the two units after it, what it counts)``.
Outcome = Tuple[float, Tuple[One, One], Dict[str, float]]


def the_diagram(
    life, repair, crews: int, crew_delay=None, **options
) -> RepairableRBD:
    """A pair alone, of these models."""
    return RepairableRBD(
        [("s", "pair"), ("pair", "t")],
        {
            "pair": {
                "reliability": life,
                "repairability": repair,
                "standby": {"units": 2, "k": 1, **options},
            }
        },
        repair_crews=1 if crews == 1 else 2 if crew_delay else None,
        crew_delay=crew_delay,
    )


@dataclass(frozen=True)
class Standby:
    """Two alike units. One works; the other waits, its life used at
    ``ageing`` of the pace of one that works, and takes over with the
    chance ``switches``. ``crews`` units can be repaired at once."""

    life: Stages
    repair: Stages
    ageing: float = 0.0
    crews: int = 2
    switches: float = 1.0
    #: How many of the repair's stages, alike, are the crew's delay.
    delay: int = 0

    def rbd(self) -> RepairableRBD:
        repair, delay = self.repair, None
        if self.delay:
            # A share of the work may take no time, and be the delay alone.
            *quick, (_, count, rate) = repair.routes
            work = Stages(
                ((1.0, count - self.delay, rate),),
                at_once=sum(share for share, _, _ in quick),
            )
            wait = replace(repair, routes=((1.0, self.delay, rate),))
            repair, delay = work, wait.model()
        return the_diagram(
            self.life.model(),
            repair.model(),
            self.crews,
            delay,
            dormancy_factor=self.ageing,
            switching_probability=self.switches,
        )

    def mended(self, other: One) -> List[Tuple[float, One]]:
        """A unit just failed: in repair, or waiting while the one crew is
        at the ``other``."""
        if other[0] == REPAIR and self.crews == 1:
            return [(1.0, (QUEUE, None))]
        return self.repairs()

    def repairs(self) -> List[Tuple[float, One]]:
        """A repair starts."""
        at_once = self.repair.at_once
        begun: List[Tuple[float, One]] = [
            ((1 - at_once) * p, (REPAIR, stage))
            for p, stage in self.repair.begins()
        ]
        return begun + ([(at_once, MENDED)] if at_once else [])

    def back(self, other: One) -> List[Outcome]:
        """A unit's repair is over, beside the ``other``. The crew goes to
        the one that waits for it."""
        begun = self.repairs() if other[0] == QUEUE else [(1.0, other)]
        return [
            (p * q, *rest)
            for p, then in begun
            for q, *rest in (
                self.waits(then) if then[0] == ON else self.works(None, then)
            )
        ]

    def settled(self, outcomes: List[Outcome]) -> List[Outcome]:
        """``outcomes`` with the repairs that take no time over: what they
        come to at that instant."""
        now = [(p, _alike(units), counts) for p, units, counts in outcomes]
        if not self.repair.at_once:
            return now
        over: List[Outcome] = []
        while now:
            chances: Counter = Counter()
            counted: Dict[Hashable, Counter] = {}
            for p, units, counts in now:
                if MENDED not in units:
                    over.append((p, units, counts))
                    continue
                chances[units] += p  # type: ignore[assignment]
                so_far = counted.setdefault(units, Counter())
                for name, count in counts.items():
                    so_far[name] += p * count  # type: ignore[assignment]
            now = [
                (
                    p * q,
                    _alike(after),
                    {
                        name: counted[units][name] / p + more.get(name, 0)
                        for name in {*counted[units], *more}
                    },
                )
                for units, p in chances.items()
                if p > LEAST
                for q, after, more in self.back(units[1 - units.index(MENDED)])
            ]
        return over

    def fails(self, other: One, counts={}) -> List[Outcome]:
        """The unit that works fails. The other takes over if it waits and
        the switch works; or the pair is down."""
        counts = dict(Counter(counts) + Counter({"units": 1}))
        down = dict(Counter(counts) + Counter({"pair": 1}))
        out: List[Outcome] = []
        for p, mine in self.mended(other):
            takes = self.switches if other[0] == SPARE else 0.0
            out.append((p * (1 - takes), (mine, other), down))
            if takes:
                out += [
                    (p * takes * q, state, more)
                    for q, state, more in self.works(other[1], mine, counts)
                ]
        return [each for each in out if each[0] > 0]

    def works(self, stage, other: One, counts={}) -> List[Outcome]:
        """A unit is put to work, at a stage of its life or new."""
        if stage is not None:
            return [(1.0, ((ON, stage), other), dict(counts))]
        dead = self.life.at_once
        out: List[Outcome] = [
            ((1 - dead) * p, ((ON, begun), other), dict(counts))
            for p, begun in self.life.begins()
        ]
        if dead:
            out += [
                (dead * p, state, more)
                for p, state, more in self.fails(other, counts)
            ]
        return out

    def waits(self, beside: One) -> List[Outcome]:
        """A new unit starts to wait. One that ages is found at once if it
        is dead on arrival, and one that does not as it is called on."""
        if not self.ageing:
            return [(1.0, (beside, (SPARE, None)), {})]
        dead = self.life.at_once
        out: List[Outcome] = [
            ((1 - dead) * p, (beside, (SPARE, begun)), {})
            for p, begun in self.life.begins()
        ]
        if dead:
            out += [
                (dead * p, (beside, mine), {"units": 1})
                for p, mine in self.mended(beside)
            ]
        return out

    def begins(self) -> List[Outcome]:
        """Both new at 0."""
        out: List[Outcome] = []
        for p, (one, other), counts in self.works(None, (SPARE, None)):
            if not self.ageing or other[0] != SPARE:
                out.append((p, (one, other), counts))
                continue
            out += [
                (p * q, units, dict(Counter(counts) + Counter(more)))
                for q, units, more in self.waits(one)
            ]
        return out

    def moves(self, state) -> List[Outcome]:
        out: List[Outcome] = []
        for (what, stage), other in (state, state[::-1]):
            law = self.repair if what == REPAIR else self.life
            pace = self.ageing if what == SPARE else 1.0
            if what == QUEUE or not pace:
                continue
            (route, left), after = stage, []
            if left > 1:
                after = [(1.0, ((what, (route, left - 1)), other), {})]
            elif what == ON:
                after = self.fails(other)
            elif what == SPARE:
                after = [
                    (p, (other, mine), {"units": 1})
                    for p, mine in self.mended(other)
                ]
            else:
                after = self.back(other)
            out += [
                (pace * law.rate(stage) * p, units, counts)
                for p, units, counts in self.settled(after)
            ]
        return [each for each in out if each[0] > 0]

    def chain(self) -> Chain:
        start: Counter = Counter()
        begun: Counter = Counter()
        for p, units, counts in self.settled(self.begins()):
            start[units] += p  # type: ignore[assignment]
            for name, count in counts.items():
                begun[name] += p * count  # type: ignore[assignment]
        return Chain(
            start,
            self.moves,
            lambda units: {"downtime": 1.0} if down(units) else {},
            begun=begun,
        )


def _alike(units):
    """The units are alike: which is which does not matter."""
    return tuple(sorted(units, key=repr))


def down(units) -> bool:
    return all(what != ON for what, _ in units)


def over_time(pair: Standby, times, step: float):
    """What the package says of a pair at whole numbers of a ``step``."""
    rbd, times = pair.rbd(), np.asarray(times)
    at, t = pair.chain().follow(times, step), times * step
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t),
        at.probability(down),
    )
    yield Answer(
        "RepairableRBD.mission_unavailability",
        lambda: rbd.mission_unavailability(t),
        at.count("downtime") / t,
    )
    said = "RepairableRBD.expected_events "
    events = functools.cache(lambda: rbd.expected_events(t))
    yield Answer(
        said + "system_failures",
        lambda: events().system_failures,
        at.count("pair"),
    )
    yield Answer(
        said + "node_corrective",
        lambda: events().node_corrective["pair"],
        at.count("units"),
    )


def for_ever(pair: Standby):
    """What it says of the pair in the long run."""
    rbd, ever = pair.rbd(), pair.chain().long_run()
    yield Answer(
        "RepairableRBD.mean_unavailability",
        lambda: rbd.mean_unavailability(),
        ever["downtime"],
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        lambda: rbd.system_failure_frequency(),
        ever["pair"],
    )


def no_time(rng) -> float:
    """The share of the repairs that takes no time, if any. (Drawn apart, so
    that a seed's pair is otherwise what it was without.)"""
    apart = rng.spawn(1)[0]
    return float(apart.uniform(0, 0.5)) if apart.random() < 0.4 else 0.0


def a_pair(rng, most: int, **given) -> Tuple[Standby, float]:
    """A pair drawn from the range, its times of up to ``most`` stages, and
    its mean life."""
    mean = float(1000 * np.exp(rng.uniform(-1, 1)))
    life = a_time(rng, mean, int(rng.integers(1, most + 1)))
    if len(life.routes) == 1 and rng.random() < 0.4:
        share = float(rng.uniform(0.01, 0.5))
        kind = rng.choice(["at_once", "never"], p=[0.7, 0.3])
        life = replace(life, **{str(kind): share})
    repair = a_time(
        rng, mean * 10 ** rng.uniform(-5, 0), int(rng.integers(2, 9))
    )
    if len(repair.routes) == 1:
        repair = replace(repair, at_once=no_time(rng))
    if rng.random() < 0.4:
        given["switches"] = float(rng.uniform(0.3, 1))
    return Standby(life, repair, **given), mean


def some_times(rng) -> np.ndarray:
    """Whole numbers of a 64th of a mean life, up to 100 of those."""
    wide = np.exp(rng.uniform(0, np.log(6400), 6))
    return np.unique(np.round(wide)).astype(int)


@drawn(HOW)
def cold_with_a_crew_each(rng):
    """A cold pair, both units repaired at once, over time."""
    pair, mean = a_pair(rng, 60)
    yield from over_time(pair, some_times(rng), mean / 64)


@drawn(HOW)
def cold_with_one_crew(rng):
    """A cold pair, one repair at a time, over time."""
    pair, mean = a_pair(rng, 60, crews=1)
    yield from over_time(pair, some_times(rng), mean / 64)


@drawn(HOW)
def warm_with_one_crew(rng):
    """A warm or hot pair, one repair at a time, over time."""
    ageing = float(rng.choice([rng.uniform(0.02, 1), 1.0], p=[0.8, 0.2]))
    pair, mean = a_pair(rng, 6, crews=1, ageing=ageing)
    yield from over_time(
        replace(pair, switches=1.0), some_times(rng), mean / 64
    )


@drawn(HOW)
def warm_with_a_crew_each(rng):
    """A warm or hot pair, both units repaired at once, over time."""
    ageing = float(rng.choice([rng.uniform(0.02, 1), 1.0], p=[0.8, 0.2]))
    pair, mean = a_pair(rng, 6, crews=2, ageing=ageing)
    yield from over_time(
        replace(pair, switches=1.0), some_times(rng), mean / 64
    )


@drawn(HOW)
@drawn_again
def with_a_crew_s_delay(rng):
    """A pair whose crews take time to come before every repair: the first of
    its stages. In the long run, and a cold one over time."""
    ageing = float(rng.choice([0.0, rng.uniform(0.02, 1)]))
    crews = int(rng.integers(1, 3))
    pair, mean = a_pair(rng, 6, crews=crews, ageing=ageing)
    count = int(rng.integers(2, 9))
    rate = count / (mean * 10 ** float(rng.uniform(-4, 0)))
    delay, quick = int(rng.integers(1, count)), no_time(rng)
    routes = ((quick, delay, rate),) if quick else ()
    pair = replace(
        pair,
        repair=Stages((*routes, (1 - quick, count, rate))),
        delay=delay,
    )
    if not pair.life.never:
        yield from for_ever(pair)
    if not ageing:
        yield from over_time(pair, some_times(rng), mean / 64)


def guaranteed(rng, at_once: bool):
    """A cold pair's life with a guaranteed time and its repair, at times
    with one too: each its model and its ``Shape``; and the mean of what
    the life lasts past its guarantee."""
    mean = float(1000 * np.exp(rng.uniform(-1, 1)))
    kind, params, law = a_shape(rng, mean)
    offset = mean * 10 ** float(rng.uniform(-1, 1))
    dead = float(rng.uniform(0.01, 0.5)) if at_once else 0.0
    shares = {"f0": dead} if dead else {}
    life = kind.from_params(params, gamma=offset, **shares)
    typical = (mean + offset) * 10 ** float(rng.uniform(-4, 0))
    kind, params, its = a_shape(rng, typical)
    wait = 0.0
    if rng.random() < 0.3:
        # Beside the repairs, or beside the lives' guarantee.
        beside = typical if rng.random() < 0.5 else offset
        wait = beside * float(rng.uniform(0.1, 3))
    shares = {"gamma": wait} if wait else {}
    at_once = no_time(rng)
    if at_once:
        shares["f0"] = at_once
    repair = kind.from_params(params, **shares)
    repairs = Shape(its, wait, at_once)
    return life, Shape(law, offset, dead), repair, repairs, mean


def by_waves(rbd, lives: Shape, repairs: Shape, switches: float, t):
    """What the package says of a cold pair with one crew at the times
    ``t``."""
    each = [waves.values(lives, repairs, switches, at) for at in t]
    keep = np.isfinite(each).all(axis=1)  # those it can say
    if not keep.any():
        return
    t = t[keep]
    down, downtime, pair, units = np.transpose(each)[:, keep]
    events = functools.cache(lambda: rbd.expected_events(t))
    said = "RepairableRBD.expected_events "
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t),
        down,
    )
    yield Answer(
        "RepairableRBD.mission_unavailability",
        lambda: rbd.mission_unavailability(t),
        downtime / t,
    )
    yield Answer(
        said + "system_failures", lambda: events().system_failures, pair
    )
    yield Answer(
        said + "node_corrective",
        lambda: events().node_corrective["pair"],
        units,
    )


@drawn("Laplace transforms from each guaranteed time on (waves)")
def just_after_each_guaranteed_time(rng):
    """A cold pair, one repair at a time, whose lives have a guaranteed
    time: soon after once to four times it, as its failures start again."""
    life, lives, repair, repairs, mean = guaranteed(rng, rng.random() < 0.3)
    switches = float(rng.uniform(0.3, 1)) if rng.random() < 0.4 else 1.0
    rbd = the_diagram(life, repair, 1, switching_probability=switches)
    since = mean * 10 ** rng.uniform(-4, -0.5, 4)
    t = np.sort(np.arange(1, 5) * lives.offset + since)
    yield from by_waves(rbd, lives, repairs, switches, t)


@drawn("Laplace transforms from the end of each repair on (waves)")
@drawn_again
def with_repairs_of_a_fixed_length(rng):
    """A cold pair, one repair at a time, each as long: at any time, and just
    after so many repairs or guaranteed times."""
    mean = float(1000 * np.exp(rng.uniform(-1, 1)))
    kind, params, law = a_shape(rng, mean)
    offset = mean * 10 ** float(rng.uniform(-1, 1))
    offset = offset if rng.random() < 0.3 else 0.0
    never = float(rng.uniform(0.01, 0.5)) if rng.random() < 0.15 else 0.0
    options = {"gamma": offset} if offset else {}
    options.update({"lfp_p": 1 - never} if never else {})
    lasts = (mean + offset) * 10 ** float(rng.uniform(-5, 0.5))
    switches = float(rng.uniform(0.3, 1)) if rng.random() < 0.4 else 1.0
    rbd = the_diagram(
        kind.from_params(params, **options),
        surv.ExactEventTime.from_params([lasts]),
        1,
        switching_probability=switches,
    )
    soon = mean * 10 ** rng.uniform(-4, -0.5, 3)
    t = np.r_[
        rng.integers(0, 4, 3) * lasts + rng.integers(0, 4, 3) * offset + soon,
        (mean + offset) * np.exp(rng.uniform(np.log(0.03), np.log(20), 3)),
    ]
    lives = Shape(law, offset, never=never)
    repairs = Shape(waves.Fixed(), lasts)
    yield from by_waves(rbd, lives, repairs, switches, np.sort(t))


@drawn("both units' first failures, by quadrature (waves.both_down)")
def just_after_twice_the_guaranteed_time(rng):
    """A cold pair, both units repaired at once, whose lives have a
    guaranteed time: soon after the first time that both may be down."""
    life, lives, repair, repairs, mean = guaranteed(rng, False)
    since = mean * 10 ** rng.uniform(-4, -1, 2)
    # Before a third life can end.
    since = np.sort(np.minimum(since, 0.99 * lives.offset))
    rbd = the_diagram(life, repair, 2)
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(2 * lives.offset + since),
        np.array([waves.both_down(lives, repairs, y) for y in since]),
    )


@drawn(HOW)
def in_the_long_run(rng):
    """A pair of any kind: cold to hot, one crew or a crew each, the switch
    sure or not."""
    ageing = float(rng.choice([0.0, rng.uniform(0.02, 1), 1.0]))
    crews = int(rng.integers(1, 3))
    pair, _ = a_pair(rng, 8 if ageing else 60, crews=crews, ageing=ageing)
    if not pair.life.never:
        yield from for_ever(pair)
    else:
        # Sooner or later a unit that never fails operates.
        yield Answer(
            "RepairableRBD.mean_unavailability",
            lambda: pair.rbd().mean_unavailability(),
            0.0,
        )


@dataclass(frozen=True)
class Either:
    """A time of one of two laws (scipy's), the second for the share
    ``slow``: as ``Shape`` asks for a law."""

    quick: Any
    other: Any
    slow: float

    def _of(self, name, *given):
        one, two = (getattr(e, name)(*given) for e in (self.quick, self.other))
        return (1 - self.slow) * one + self.slow * two

    def mean(self) -> float:
        return self._of("mean")

    def spread(self) -> float:
        """The standard deviation over the mean."""
        return float(np.sqrt(self._of("moment", 2) / self.mean() ** 2 - 1))

    def pdf(self, x):
        return self._of("pdf", x)

    def cdf(self, x):
        return self._of("cdf", x)

    def sf(self, x):
        return self._of("sf", x)

    def ppf(self, p) -> float:
        """No later than it."""
        return min(self.quick.ppf(p), self.other.ppf(p))

    def isf(self, p) -> float:
        """No sooner than it."""
        return max(self.quick.isf(p), self.other.isf(p))


def uneven(rng, mean: float) -> Tuple[Any, Shape]:
    """A repair of any kind and spread, of about the ``mean``: log-normal,
    Weibull, gamma or a mixture of two of a kind (most of them quick, say,
    and a few that wait for a part); at times never less than so long, or a
    share of them in no time. Its model and its ``Shape``."""
    kind, params, law = a_shape(rng, mean)
    if rng.random() < 0.25:
        slow = float(rng.uniform(0.02, 0.5))
        longer = mean * 10 ** float(rng.uniform(0, 1.5))
        while True:
            other, more, its = a_shape(rng, longer)
            both = Either(law, its, slow)
            if other is kind and both.spread() <= RANGE["spread of a life"][1]:
                break
        weights = [1 - slow, slow]
        model = surv.MixtureModel.from_params(kind, [params, more], weights)
        return model, Shape(both)
    given, shares = {}, {}
    if rng.random() < 0.15:
        shares["offset"] = given["gamma"] = mean * float(rng.uniform(0.1, 3))
    at_once = no_time(rng) if rng.random() < 0.4 else 0.0
    if at_once:
        shares["at_once"] = given["f0"] = at_once
    return kind.from_params(params, **given), Shape(law, **shares)


def long_run_by_hand(
    rate, ageing, crews, repair: Shape
) -> Tuple[float, float]:
    """The unavailability and the failures per unit time of a pair whose
    units fail at a constant ``rate``, a spare at ``ageing`` times that, for
    a repair of any law.

    With a crew each, how many are under repair has the chances of Erlang's
    loss formula, in which nothing of the repair but its mean counts. With
    one crew, a repair starts with the other unit working, which fails
    before it is over with some chance (the next repair then starts as it
    ends), and otherwise both are ready again."""
    first = rate * (1 + ageing)
    if crews > 1:
        one = first * repair.mean
        two = one * rate * repair.mean / 2
        whole = 1 + one + two
        return two / whole, rate * one / whole
    lasts, chance = repair.points()
    lasts[1:] += repair.wait()  # (all but those in no time, the first)
    x = rate * lasts
    down = np.where(
        x < 1e-3, x**2 * (0.5 - x / 6 + x**2 / 24), x + np.expm1(-x)
    )
    fails = chance @ -np.expm1(-x)
    cycle = repair.mean + (1 - fails) / first
    return chance @ down / rate / cycle, fails / cycle


@drawn(
    "closed form: Erlang's loss formula for a crew each, whatever the "
    "repair's law (B. A. Sevastyanov, Theory of Probability and Its "
    "Applications 2(1), 1957, pages 104 to 112), and one repair's integral "
    "for one crew"
)
def in_the_long_run_with_any_repair(rng):
    """A cold, warm or hot pair of units that fail at a constant rate,
    repaired in a time of any law: log-normal, Weibull, gamma or a
    mixture."""
    mean = float(1000 * np.exp(rng.uniform(-1, 1)))
    ageing = float(rng.choice([0.0, rng.uniform(0.02, 1), 1.0]))
    crews = int(rng.integers(1, 3))
    model, repair = uneven(rng, mean * within(rng, TAKES))
    life = surv.Exponential.from_params([1 / mean])
    rbd = the_diagram(life, model, crews, dormancy_factor=ageing)
    down, failures = long_run_by_hand(1 / mean, ageing, crews, repair)
    yield Answer(
        "RepairableRBD.mean_unavailability", rbd.mean_unavailability, down
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        failures,
    )


@drawn("two units that know nothing of each other, each alone (transform)")
def hot_with_a_crew_each(rng):
    """A hot pair with a crew each, of lives and repairs of any law: two
    units on their own, down where both are. In the long run and over
    time."""
    mean = float(1000 * np.exp(rng.uniform(-1, 1)))
    life, its = a_life(rng, mean, never=False)
    model, repair = uneven(rng, mean * within(rng, TAKES))
    rbd = the_diagram(life, model, 2, dormancy_factor=1.0)
    each = 1 / (its.mean + repair.mean)
    down = repair.mean * each
    yield Answer(
        "RepairableRBD.mean_unavailability", rbd.mean_unavailability, down**2
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        2 * down * each,
    )
    if repair.offset:  # (which ``Repaired`` does not take)
        return
    # (One far ahead takes minutes to follow: up to three lives.)
    t = np.sort(mean * 10 ** rng.uniform(-3, 0.5, 4))
    unit = Repaired(its, repair)
    alone, _, failures, _ = agreed(
        unit.values(t), unit.values(t, other=True), rtol=1e-5
    )
    keep = np.isfinite(alone + failures)  # those it can say
    if not keep.any():
        return
    t, alone, failures = t[keep], alone[keep], failures[keep]
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t),
        alone**2,
    )
    yield Answer(
        "RepairableRBD.expected_events node_corrective",
        lambda: rbd.expected_events(t).node_corrective["pair"],
        2 * failures,
    )
