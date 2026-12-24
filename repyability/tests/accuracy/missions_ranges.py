"""How sure a mission's and a campaign's values are, from what is known of
their lives: closed forms, and every state counted.

The ranges come from draws of the lives. Three things are checked: that the
draws are what the records say (their percentiles, against closed forms),
that each is worked out right (a mission or a campaign given one other set
of lives to draw is that one, every state counted), and each record's share
of the variance.

A rate fitted to ``n`` failures is drawn log-normal about its estimate, its
logarithm's standard deviation ``1 / sqrt(n)``. What only rises or falls
with the rate then has its percentiles at the rate's own.
"""

import copy
import math
from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional

import numpy as np
import surpyval as surv
from scipy.optimize import brentq
from scipy.stats import norm

from repyability import (
    Campaign,
    Leg,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
)
from repyability.tests.accuracy.missions_repairs import HOW, SHAPES, steady
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Stages

#: The percentiles compared.
LEVELS = np.array([5.0, 50.0, 95.0])

RATE = (
    "closed form: a rate fitted to n failures is drawn log-normal about its "
    "estimate, log l's standard deviation 1 / sqrt(n), and "
)


def on_record(mean: float, n: int):
    """An exponential life fitted to ``n`` failures of that mean."""
    lives = -np.log1p(-(np.arange(n) + 0.5) / n)
    return surv.Exponential.fit(mean * lives / lives.mean())


def in_line(models: dict) -> NonRepairableRBD:
    """The blocks one after another, all needed."""
    way = ["s", *models, "t"]
    return NonRepairableRBD(list(zip(way, way[1:])), models)


def percentiles(value, rates):
    """The percentiles of ``value(rate)`` over a rate whose own are
    ``rates``: it only rises, or only falls, with the rate."""
    return np.sort(np.array([value(rate) for rate in rates]), axis=0)


# ----------------------------------------------------------------------
# What the records say
# ----------------------------------------------------------------------


@problem(RATE + "R(t) = exp(-l t)")
def a_pump_on_record():
    """A pump known from 400 failures, 1,000 hours apart on average, on a
    mission of 100 hours out and 300 back."""
    line = in_line({"pump": on_record(1000.0, 400)})
    mission = PhasedMission([("out", 100.0, line), ("back", 300.0, line)])
    draws = {"n_draws": 512, "sampling": "sobol", "seed": 1}
    rates = np.exp(norm.ppf(LEVELS / 100) / math.sqrt(400)) / 1000
    times = np.array([1.0, 100.0, 250.0])
    yield Answer(
        "PhasedMission.sf_uncertainty",
        lambda: mission.sf_uncertainty(**draws).percentile(LEVELS),
        percentiles(lambda rate: math.exp(-400 * rate), rates),
    )
    yield Answer(
        "PhasedMission.sf_uncertainty",
        lambda: mission.sf_uncertainty(times, **draws).percentile(LEVELS),
        percentiles(lambda rate: np.exp(-times * rate), rates),
    )

    def in_phases():
        found = mission.phase_failure_probabilities_uncertainty(**draws)
        return [found[name].percentile(LEVELS) for name in ("out", "back")]

    yield Answer(
        "PhasedMission.phase_failure_probabilities_uncertainty",
        in_phases,
        percentiles(
            lambda rate: np.array(
                [
                    -math.expm1(-100 * rate),
                    math.exp(-100 * rate) - math.exp(-400 * rate),
                ]
            ),
            rates,
        ).T,
    )
    yield Answer(
        "PhasedMission.bx_life_uncertainty",
        lambda: mission.bx_life_uncertainty(10.0, **draws).percentile(LEVELS),
        percentiles(lambda rate: -math.log(0.9) / rate, rates),
    )
    yield Answer(
        "PhasedMission.mean_time_to_failure_uncertainty",
        lambda: mission.mean_time_to_failure_uncertainty(**draws).percentile(
            LEVELS
        ),
        percentiles(
            lambda rate: 1 / rate - 400 / math.expm1(400 * rate), rates
        ),
    )
    yield Answer(
        "PhasedMission.expected_mission_time_uncertainty",
        lambda: mission.expected_mission_time_uncertainty(**draws).percentile(
            LEVELS
        ),
        percentiles(lambda rate: -math.expm1(-400 * rate) / rate, rates),
    )


@problem(RATE + "every unit works to t with probability exp(-l t)")
def a_campaign_on_record():
    """Two aircraft, a pump each of the same record of 400 failures, 1,000
    hours apart on average: a flight of 100 hours, then a season of 200."""
    line = in_line({"pump": on_record(1000.0, 400)})
    campaign = Campaign(
        [
            Leg("flight", PhasedMission([("out", 100.0, line)])),
            Leg("season", line, duration=800.0, duty=0.25),
        ],
        members={"A": {"pump": 50.0}, "B": {}},
    )
    draws = {"n_draws": 512, "sampling": "sobol", "seed": 1}
    rates = np.exp(norm.ppf(LEVELS / 100) / math.sqrt(400)) / 1000
    ends = np.array([100.0, 300.0])

    def ranges(found, *names):
        """The percentiles of each of a result's values, by leg."""
        values = [found.uncertainty[a] for a, *_ in names]
        for i, (_, *keys) in enumerate(names):
            for key in keys:
                values[i] = values[i][key]
        return [each.percentile(LEVELS) for each in values]

    one = percentiles(lambda rate: np.exp(-ends * rate), rates)
    yield Answer(
        "Campaign.completion_uncertainty",
        lambda: ranges(
            campaign.completion_uncertainty(**draws),
            ("leg", "A"),
            ("through", "B"),
            ("every_leg",),
            ("every_through",),
        ),
        [one, one, one**2, one**2],
    )
    yield Answer(
        "Campaign.missions_completed_uncertainty",
        lambda: ranges(
            campaign.missions_completed_uncertainty(**draws),
            ("completed", "B"),
            ("every",),
        ),
        [one, 2 * one],
    )
    failing = percentiles(
        lambda rate: np.exp(-(ends - [100.0, 200.0]) * rate)
        - np.exp(-ends * rate),
        rates,
    )
    yield Answer(
        "Campaign.failures_uncertainty",
        lambda: ranges(
            campaign.failures_uncertainty(**draws),
            ("failures", "A", "pump"),
            ("demands", "pump"),
        ),
        [failing, 2 * failing],
    )


@drawn(
    "log-normal scale and shape from the likelihood's own second "
    "derivatives, one integral over the shape, and every state counted"
)
def wear_out_on_record(rng):
    """Up to four blocks of one Weibull life of any spread in the range,
    fitted to 20 to 200 failures, through one to three phases that need
    the same number of them."""
    shape, scale = np.exp(rng.uniform(np.log(0.5), np.log(8.0))), 1000.0
    failures = scale * rng.weibull(shape, int(rng.integers(20, 201)))
    name = str(rng.choice(list(SHAPES)))
    blocks, edges, holds = SHAPES[name]
    k = int(rng.integers(1, len(blocks) + 1))
    lost = np.exp(rng.uniform(np.log(1e-3), np.log(0.9)))
    hours = scale * (-math.log1p(-lost)) ** (1 / shape)
    life = surv.Weibull.fit(failures)
    vote = "v" in {node for edge in edges for node in edge}
    models = dict.fromkeys(blocks, life)
    models |= {"v": PerfectReliability} if vote else {}
    rbd = NonRepairableRBD(edges, models, k={"v": k} if vote else None)
    cuts = np.sort(rng.uniform(0, hours, int(rng.integers(0, 3))))
    mission = PhasedMission(
        [
            (f"phase {j}", length, rbd)
            for j, length in enumerate(np.diff(np.r_[0.0, cuts, hours]))
        ]
    )

    def works(survival: float) -> float:
        """Every set of blocks still working, counted."""
        return math.fsum(
            math.prod(survival if up else 1 - survival for up in state)
            for state in product((True, False), repeat=len(blocks))
            if holds({b for b, up in zip(blocks, state) if up}, k)
        )

    found = mission.sf_uncertainty(seed=int(rng.integers(1 << 30)))
    used = _weibull_percentiles(failures, hours, 1 - LEVELS / 100)
    yield Answer(
        "PhasedMission.sf_uncertainty",
        found.percentile(LEVELS),
        [works(math.exp(-hazard)) for hazard in used],
        standard_error=[_error(found.samples, level) for level in LEVELS],
    )


def _weibull_percentiles(failures, t: float, levels) -> List[float]:
    """The ``levels`` of the hazard ``(t / alpha) ** beta`` used by ``t``
    over the scale and the shape of a Weibull life drawn as a fit to exact
    ``failures`` says: their logarithms normal about the likeliest, their
    covariance the inverse of the likelihood's second derivatives there."""
    x = np.log(failures)

    def slope(b):
        weight = np.exp(b * (x - x.max()))
        return (weight * x).sum() / weight.sum() - 1 / b - x.mean()

    beta = brentq(slope, 1e-2, 1e3, xtol=1e-13)
    log_alpha = x.max() + math.log(np.exp(beta * (x - x.max())).mean()) / beta
    w = x - log_alpha
    used = np.exp(beta * w)
    tilt = beta * np.sum(used - 1 + beta * w * used)
    second = [
        [-(beta**2) * used.sum(), tilt],
        [tilt, beta * np.sum(w - w * used - beta * w**2 * used)],
    ]
    (scale, both), (_, shape) = np.linalg.inv(-np.array(second))
    # Over the shape's logarithm, z of its standard deviations from the
    # likeliest: the scale's logarithm is then normal too.
    z, weight = np.polynomial.hermite_e.hermegauss(80)
    betas = beta * np.exp(math.sqrt(shape) * z)
    centre = log_alpha + both / math.sqrt(shape) * z
    left = math.sqrt(scale - both**2 / shape)

    def below(log_used: float) -> float:
        at = (math.log(t) - log_used / betas - centre) / left
        return float((weight * norm.sf(at)).sum() / weight.sum())

    return [
        math.exp(brentq(lambda y: below(y) - level, -60, 30, xtol=1e-12))
        for level in levels
    ]


def _error(samples, level: float) -> float:
    """A percentile's standard error, from the draws about it: how many lie
    below the true one is binomial."""
    n, p = len(samples), level / 100
    few = 100 * math.sqrt(p * (1 - p) / n)
    low, high = np.percentile(samples, [max(level - few, 0), level + few])
    return float(high - low) / 2


# ----------------------------------------------------------------------
# Each draw
# ----------------------------------------------------------------------


def _others(rng, times: Dict[str, Optional[Stages]]):
    """The steady times of a system, each at another rate."""
    return {
        b: time
        and Stages(((1.0, 1, time.routes[0][2] * np.exp(rng.uniform(-1, 1))),))
        for b, time in times.items()
    }


@drawn(HOW)
def one_other_set_of_lives(rng):
    """A mission as ``standby_and_repair`` draws them, with one other life
    and repair for each block to draw from: every draw is the mission of
    those. (One draw is as good as more: all of them are the same.)"""
    mission, steps = steady(rng)
    package = mission.package()
    other = copy.copy(mission)
    other.lives = _others(rng, mission.lives)
    other.repairs = _others(rng, mission.repairs)
    given: dict = {
        b: {"reliability": [t.model()]} for b, t in other.lives.items()
    }
    for b, time in other.repairs.items():
        if time:
            given[b]["repairability"] = [time.model()]
    draws = {"uncertainty": given, "n_draws": 1, "seed": 0}
    length = sum(phase.steps for phase in mission.phases)
    own, drawn_ = [m.follow(np.r_[steps, length]) for m in (mission, other)]
    t, hours = np.asarray(steps) * mission.step, length * mission.step

    def both(found):
        """The mission's own value, then the draw's."""
        return np.concatenate([[found.nominal], found.samples])

    def by_all(value):
        return [value(own), value(drawn_)]

    yield Answer(
        "PhasedMission.sf_uncertainty",
        lambda: both(package.sf_uncertainty(**draws)),
        by_all(lambda f: f.works[-1]),
    )
    yield Answer(
        "PhasedMission.sf_uncertainty",
        lambda: both(package.sf_uncertainty(t, **draws)),
        by_all(lambda f: f.works[:-1]),
    )

    def in_phases():
        found = package.phase_failure_probabilities_uncertainty(**draws)
        return np.transpose(
            [both(found[f"phase {j}"]) for j in range(len(mission.phases))]
        )

    yield Answer(
        "PhasedMission.phase_failure_probabilities_uncertainty",
        in_phases,
        by_all(lambda f: f.in_phase),
    )
    yield Answer(
        "PhasedMission.expected_mission_time_uncertainty",
        lambda: both(package.expected_mission_time_uncertainty(**draws)),
        by_all(lambda f: hours - f.lost_time),
    )
    # (Not of a mission that cannot fail.)
    if np.all(np.asarray(by_all(lambda f: f.lost[-1])) > 0):
        yield Answer(
            "PhasedMission.mean_time_to_failure_uncertainty",
            lambda: both(package.mean_time_to_failure_uncertainty(**draws)),
            by_all(lambda f: hours - f.lost_time / f.lost[-1]),
        )
    # The time by which what the drawn missions have lost by a step (and
    # are losing more at it) is lost, where the mission itself loses it.
    lost = drawn_.lost
    losing = (drawn_.density > 0) & (lost > 0) & (lost < own.lost[-1])
    if losing[:-1].any():
        step = int(np.argmax(losing[:-1]))
        yield Answer(
            "PhasedMission.bx_life_uncertainty",
            lambda: package.bx_life_uncertainty(
                100 * lost[step], **draws
            ).samples,
            t[step],
        )


@dataclass(frozen=True)
class Flights:
    """A leg of ``count`` flights of ``hours``, each needing ``k`` where
    the diagram has a vote; and whether it swaps failed units from the
    stock, and whether they are all repaired before the next flight."""

    count: int
    hours: float
    k: int
    spares: bool
    repaired: bool


class Fleet:
    """A campaign of ``legs`` for each of the ``members``, its blocks'
    lives steady, so that a unit's age says nothing. ``stock`` is each
    block's own. ``rates`` are its blocks' failure rates."""

    def __init__(self, shape: str, legs, members, stock: Dict[str, int]):
        self.blocks, self.edges, self.holds = SHAPES[shape]
        self.legs: List[Flights] = legs
        self.members: Dict[str, Dict[str, float]] = members
        self.stock = stock

    def package(self, rates: Dict[str, float]) -> Campaign:
        """The campaign as RePyability is given it."""
        models: dict = {b: _steady(rates[b]) for b in self.blocks}
        vote = "v" in {node for edge in self.edges for node in edge}
        models |= {"v": PerfectReliability} if vote else {}
        legs = []
        for i, leg in enumerate(self.legs):
            k = {"v": leg.k} if vote else None
            rbd = NonRepairableRBD(self.edges, models, k=k)
            legs.append(
                Leg(
                    f"leg {i}",
                    PhasedMission([("flight", leg.hours, rbd)]),
                    count=leg.count,
                    every=leg.hours + len(self.blocks) + 1,
                    spares=leg.spares,
                    repair_time=1.0 if leg.repaired else None,
                )
            )
        return Campaign(legs, self.members, stock=self.stock)

    def one_by_one(self, rates: Dict[str, float]):
        """One member's expected flights completed in each leg, and each
        block's expected failures and units taken from the stock: every
        block followed from flight to flight, working or not and with how
        many units left."""
        at = {b: {(True, self.stock.get(b, 0)): 1.0} for b in self.blocks}
        completed = np.zeros(len(self.legs))
        failures, issued = [
            {b: np.zeros(len(self.legs)) for b in self.blocks} for _ in "ab"
        ]

        def moved(b, change):
            """The block's states after ``change(up, left)``, which gives
            each outcome's chance and state; the chance of any change."""
            then: dict = {}
            changed = 0.0
            for (up, left), chance in at[b].items():
                for share, state in change(up, left):
                    then[state] = then.get(state, 0.0) + chance * share
                    changed += chance * share * (state != (up, left))
            at[b] = then
            return changed

        def swapped(up, left):
            return [(1.0, (True, left - 1) if left and not up else (up, left))]

        for i, leg in enumerate(self.legs):
            for flight in range(leg.count):
                for b in self.blocks:
                    if leg.spares and not flight:
                        issued[b][i] += moved(b, swapped)
                    lost = -math.expm1(-rates[b] * leg.hours)

                    def flown(up, left, lost=lost):
                        if not up:
                            return [(1.0, (up, left))]
                        return [(1 - lost, (up, left)), (lost, (False, left))]

                    failures[b][i] += moved(b, flown)
                up = {
                    b: math.fsum(c for (up, _), c in at[b].items() if up)
                    for b in self.blocks
                }
                completed[i] += math.fsum(
                    math.prod(
                        up[b] if b in working else 1 - up[b]
                        for b in self.blocks
                    )
                    for working in _sets(self.blocks)
                    if self.holds(working, leg.k)
                )
                for b in self.blocks:
                    if leg.spares:
                        issued[b][i] += moved(b, swapped)
                    if leg.repaired:
                        moved(b, lambda up, left: [(1.0, (True, left))])
        return completed, failures, issued

    def whole(self, rates: Dict[str, float]):
        """One member's chances that every flight of each leg is completed,
        and every flight to each leg's end, with nothing swapped or
        repaired: every flight each block may fail in, or none, counted."""
        flights = [
            i for i, leg in enumerate(self.legs) for _ in range(leg.count)
        ]
        ends = np.cumsum([0.0] + [self.legs[i].hours for i in flights])
        chances = {
            b: np.r_[
                np.exp(-rates[b] * ends[:-1])
                * -np.expm1(-rates[b] * np.diff(ends)),
                math.exp(-rates[b] * ends[-1]),
            ]
            for b in self.blocks
        }
        own, through = np.zeros((2, len(self.legs)))
        for fails in product(range(len(flights) + 1), repeat=len(self.blocks)):
            chance = math.prod(
                chances[b][m] for b, m in zip(self.blocks, fails)
            )
            lost = {
                i
                for flight, i in enumerate(flights)
                if not self.holds(
                    {b for b, m in zip(self.blocks, fails) if m > flight},
                    self.legs[i].k,
                )
            }
            for i in range(len(self.legs)):
                own[i] += chance * (i not in lost)
                through[i] += chance * (not lost or min(lost) > i)
        return own, through


def _steady(rate: float):
    return surv.Exponential.from_params([rate])


def _sets(blocks):
    """Every set of the blocks."""
    for state in product((True, False), repeat=len(blocks)):
        yield {b for b, up in zip(blocks, state) if up}


@drawn('every state counted, its rules from the guide ("The rules")')
def one_other_set_of_lives_in_a_campaign(rng):
    """One or two aircraft of three or four blocks on a campaign of up to
    three legs, a flight a hundredth of a mean life long to all of it, some
    with a stock and some repaired between flights, with one other life for
    each block to draw from: every draw is the campaign of those."""
    shape = str(rng.choice(list(SHAPES)))
    blocks = SHAPES[shape][0]
    kind = str(rng.choice(["neither", "swapped", "repaired"]))
    legs = [
        Flights(
            int(rng.integers(1, 4)),
            float(1000 * np.exp(rng.uniform(np.log(1e-2), 0))),
            int(rng.integers(1, len(blocks))),
            kind == "swapped" and rng.random() < 0.7,
            kind == "repaired" and rng.random() < 0.7,
        )
        for _ in range(rng.integers(1, 4))
    ]
    members = {
        name: {b: float(rng.uniform(0, 1000)) for b in blocks}
        for name in ("A", "B")[: 1 if kind == "swapped" else 2]
    }
    stock = {b: int(rng.integers(0, 3)) for b in blocks if kind == "swapped"}
    fleet = Fleet(shape, legs, members, stock)
    own, other = (
        {b: np.exp(rng.uniform(-1, 1)) / 1000 for b in blocks} for _ in "ab"
    )
    campaign = fleet.package(own)
    draws = {
        "uncertainty": {b: [_steady(rate)] for b, rate in other.items()},
        "n_draws": 2,
        "seed": 0,
    }

    def three(found, name, *keys):
        """A value of the result, by leg, then the two draws'."""
        value, spread = getattr(found, name), found.uncertainty[name]
        for key in keys:
            value, spread = value[key], spread[key]
        return np.vstack([value, spread.samples])

    def by_all(values):
        return np.array([values[0], values[1], values[1]])

    if not any(leg.spares or leg.repaired for leg in legs):
        whole = [fleet.whole(rates) for rates in (own, other)]
        yield Answer(
            "Campaign.completion_uncertainty",
            lambda: [
                three(found, *names)
                for found in [campaign.completion_uncertainty(**draws)]
                for names in (
                    ("leg", "A"),
                    ("through", [*members][-1]),
                    ("every_leg",),
                    ("every_through",),
                )
            ],
            [
                by_all([w[part] ** power for w in whole])
                for power in (1, len(members))
                for part in (0, 1)
            ],
        )
    each = [fleet.one_by_one(rates) for rates in (own, other)]
    yield Answer(
        "Campaign.missions_completed_uncertainty",
        lambda: [
            three(found, *names)
            for found in [campaign.missions_completed_uncertainty(**draws)]
            for names in (("completed", "A"), ("every",))
        ],
        [by_all([e[0] * count for e in each]) for count in (1, len(members))],
    )
    b = str(rng.choice(list(blocks)))
    yield Answer(
        "Campaign.failures_uncertainty",
        lambda: [
            three(found, *names)
            for found in [campaign.failures_uncertainty(**draws)]
            for names in (("failures", "A", b), ("demands", b), ("issued", b))
        ],
        [
            by_all([e[part][b] * count for e in each])
            for part, count in ((1, 1), (1, len(members)), (2, len(members)))
        ],
    )


# ----------------------------------------------------------------------
# Whose record
# ----------------------------------------------------------------------


@drawn(
    "a variance's first-order terms, each slope with every phase each block "
    "may fail in, or none, counted"
)
def whose_record_to_add_to(rng):
    """Three or four blocks, each with a record of its own of 10 to 200
    failures, through one to three phases that need different numbers of
    them: each one's share of the variance of the mission's reliability."""
    shape = str(rng.choice(list(SHAPES)))
    blocks, edges, holds = SHAPES[shape]
    means = {b: 1000 * np.exp(rng.uniform(-1, 1)) for b in blocks}
    records = {b: int(rng.integers(10, 201)) for b in blocks}
    models: dict = {b: on_record(means[b], records[b]) for b in blocks}
    vote = "v" in {node for edge in edges for node in edge}
    models |= {"v": PerfectReliability} if vote else {}
    needed = [int(k) for k in rng.integers(1, len(blocks), rng.integers(1, 4))]
    hours = 1000 * np.exp(rng.uniform(np.log(1e-2), np.log(2)))
    lengths = hours * rng.dirichlet(np.full(len(needed), 2.0))
    mission = PhasedMission(
        [
            (
                f"phase {j}",
                length,
                NonRepairableRBD(edges, models, k={"v": k} if vote else None),
            )
            for j, (k, length) in enumerate(zip(needed, lengths))
        ]
    )
    # The chance of failing in each phase, or in none, and its slope in the
    # rate.
    ends = np.r_[0.0, np.cumsum(lengths)]
    chance, slope = {}, {}
    for b in blocks:
        lasts = np.exp(-ends / means[b])
        falls = -ends * lasts
        chance[b] = np.r_[lasts[:-1] - lasts[1:], lasts[-1]]
        slope[b] = np.r_[falls[:-1] - falls[1:], falls[-1]]
    slopes = dict.fromkeys(blocks, 0.0)
    for fails in product(range(len(needed) + 1), repeat=len(blocks)):
        state = dict(zip(blocks, fails))
        if all(
            holds({b for b in blocks if state[b] > j}, k)
            for j, k in enumerate(needed)
        ):
            for b in blocks:
                slopes[b] += math.prod(
                    (slope if other == b else chance)[other][state[other]]
                    for other in blocks
                )
    # A rate fitted to n failures has the variance rate ** 2 / n.
    parts = np.array(
        [(slopes[b] / means[b]) ** 2 / records[b] for b in blocks]
    )
    yield Answer(
        "PhasedMission.uncertainty_importance",
        lambda: [
            mission.uncertainty_importance().first_order[b] for b in blocks
        ],
        parts / parts.sum(),
    )
    yield Answer(
        "PhasedMission.uncertainty_importance variance",
        lambda: mission.uncertainty_importance().variance,
        parts.sum(),
    )
