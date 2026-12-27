"""The first failure of systems whose components are tested, or replaced,
at an interval.

Each right answer follows every state of the system up to its first failure
(``chain.Chain``), what happens at each date a matrix of its own, or is a
closed form."""

import math

import numpy as np
from scipy import integrate

from repyability import RepairableRBD
from repyability.tests.accuracy.parts import Alone, Diagram, fixed
from repyability.tests.accuracy.repairable import (
    SHAPES,
    a_first_test,
    a_length,
    a_life,
    a_time,
    an_arrangement,
    an_interval,
    drawn_times,
    on_dates,
)
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Unit
from repyability.tests.accuracy.unrepaired import Life

SAID = "RepairableRBD."
HOW = "each state of the system up to its first failure, from date to date"


class InTurn(Diagram):
    """A diagram at whose dates each unit's work is done in turn, as the
    guide has it: one put in dead fails then, before the next one's, and is
    the system's failure if the system works with it and not without; one that
    goes off line for its work is not."""

    def _counted(self, before, after, counts, meanwhile, cause):
        if cause != "planned outages":
            return super()._counted(before, after, counts, meanwhile, cause)
        up, then = set(self.up(before)), self.up(after)
        for name in self.units:
            if (name, "failures") in counts:
                if self.works(up | {name}) and not self.works(up - {name}):
                    return {**counts, "failures": 1.0}
            up = up | {name} if name in then else up - {name}
        return counts


def until_it_fails(rng, units, edges, votes, longest):
    """What the diagram of ``units`` says of its first failure."""
    parts = [Alone(name, unit) for name, unit in units.items()]
    diagram = InTurn(parts, edges, votes)
    times = drawn_times(rng, longest, 1)
    at = diagram.chain(stop=True).follow(
        times, schedule=diagram.schedule(int(times[-1]))
    )
    failed = at.probability(lambda state: state == "failed")
    rbd = diagram.rbd()
    yield Answer(
        SAID + "first_failure_sf",
        lambda: rbd.first_failure_sf(times),
        at.probability(lambda state: state != "failed"),
    )
    yield Answer(
        SAID + "first_failure_sf 1 - sf",
        lambda: 1 - rbd.first_failure_sf(times),
        failed,
        size=np.maximum(failed, failed.max() / 1000),
    )


@drawn(HOW)
def first_failures_of_replaced_units(rng):
    """One to three units replaced on dates, in no time or in one that
    varies, that wear out or do not."""
    names, edges, votes = an_arrangement(rng)
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every, units = an_interval(rng, mean), {}
    for name in names:
        time = None
        if rng.random() < 0.4:
            time = a_time(rng, a_length(rng, mean, every), 2, one=True)
        units[name] = Unit(
            a_life(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 3, one=True),
            a_time(rng, a_length(rng, mean, 3 * every), 2, one=True),
            replaced=(every * int(rng.integers(1, 3)), time),
        )
    longest = max(on_dates(mean, every), 10)
    yield from until_it_fails(rng, units, edges, votes, longest)


@drawn(HOW)
def first_failures_of_tested_units(rng):
    """One to three units whose failures tests find, on the same dates or
    not, in no time or in one that varies, some of which miss some."""
    names, edges, votes = an_arrangement(rng)
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every, units = max(2, an_interval(rng, mean)), {}
    for name in names:
        time = repair = None
        if rng.random() < 0.4:
            time = a_time(rng, a_length(rng, mean, every / 30), 1)
        if rng.random() < 0.7:
            repair = a_time(rng, a_length(rng, mean, 3 * every), 1)
        found, full = 1.0, 1
        if rng.random() < 0.4:
            found = float(rng.uniform(0.3, 0.99))
            full = int(rng.integers(2, 5))
        units[name] = Unit(
            a_life(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 3, one=True),
            repair,
            tested=(every, a_first_test(rng, every), time, found, full),
        )
    longest = max(on_dates(mean, every), 10)
    yield from until_it_fails(rng, units, edges, votes, longest)


@problem("closed form")
def first_failures_by_hand():
    """Two units tested together and mended at once, which fail the system
    in an interval if both fail in it; and one replaced at an age, in a time
    that is no failure."""
    rate, every = 1 / 50_000, 8_760.0
    fails = -math.expm1(-rate * every)
    tested = RepairableRBD(
        SHAPES["parallel"][1],
        dict.fromkeys(
            "ab",
            {
                "reliability": Life("exponential", (rate,)).model(),
                "repairability": "instant",
                "inspection": {"interval": every},
            },
        ),
    )
    years = np.array([1.0, 10.0, 40.0, 1000.0])
    both = integrate.quad(
        lambda t: 1 - math.expm1(-rate * t) ** 2, 0, every, epsabs=0
    )[0]
    yield Answer(
        SAID + "first_failure_sf",
        lambda: tested.first_failure_sf(years * every),
        (1 - fails**2) ** years,
    )
    yield Answer(
        SAID + "mean_time_to_first_failure",
        tested.mean_time_to_first_failure,
        both / fails**2,
    )
    life, age, takes = Life("weibull", (20_000.0, 3.0)), 4_000.0, 24.0
    replaced = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": life.model(),
                "repairability": "instant",
                "preventive": {
                    "interval": age,
                    "duration": fixed(takes),
                },
            }
        },
    )
    lasts = math.exp(-((age / 20_000.0) ** 3))
    up = integrate.quad(
        lambda t: math.exp(-((t / 20_000.0) ** 3)), 0, age, epsabs=0
    )[0]
    yield Answer(
        SAID + "mean_time_to_first_failure",
        replaced.mean_time_to_first_failure,
        (up + takes * lasts) / (1 - lasts),
    )
