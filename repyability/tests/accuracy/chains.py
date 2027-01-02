"""Systems given by their states and the rates between them, against the
matrix exponential in 150 digits, closed forms and published examples;
diagrams whose components need others to work, against the states of their
parts followed one by one; and how long until systems of units of any lives
and repairs first fail."""

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Tuple

import numpy as np
import surpyval as surv
from scipy import special

from repyability import (
    Cascade,
    FunctionalDependency,
    MarkovModel,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    RepairableRBD,
)
from repyability.tests.accuracy import diagrams, tied, unrepaired
from repyability.tests.accuracy.chain import as_events
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.repairable import drawn_times
from repyability.tests.accuracy.shared import estimated
from repyability.tests.accuracy.standard import (
    Answer,
    drawn,
    often,
    problem,
    within,
)
from repyability.tests.accuracy.unrepaired import slopes_beside

HOW = "the matrix exponential, and linear equations solved, in 150 digits"
SAID = "MarkovModel."

#: Digits enough for a time of ``FOR_EVER``, by which any chain here has
#: settled, to be doubled up to with a hundred left.
DIGITS, FOR_EVER = 150, 10**40

Move = Tuple[int, int]


@dataclass
class States:
    """A system of states 0, 1, ..., that moves from one to another at the
    ``rates``, from the distribution ``start``. It delivers its ``level``
    in each state, and is up where that is above 0. A state costs its
    ``each`` per unit of time, and a move its ``every``."""

    rates: Dict[Move, float]
    level: List[float]
    start: List[float]
    each: Dict[int, float] = field(default_factory=dict)
    every: Dict[Move, float] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.level)

    @property
    def up(self) -> List[int]:
        return [i for i, level in enumerate(self.level) if level > 0]

    def model(self) -> MarkovModel:
        return MarkovModel(
            range(self.size),
            self.rates,
            capacity=dict(enumerate(self.level)),
            start={i: p for i, p in enumerate(self.start) if p > 0},
            cost_rates=self.each,
            move_costs=self.every,
        )

    def followed(self, time, killed=0.0, ends=()) -> Tuple[list, list]:
        """The probability of each state at ``time``, and the mean time in
        it by then, each moment ``s`` of it counted for ``exp(-killed *
        s)``; the states in ``ends`` never left."""
        n = self.size
        both = mpmath.zeros(2 * n)
        for (i, j), rate in self.rates.items():
            if i not in ends:
                both[i, j] += mpmath.mpf(rate)
                both[i, i] -= mpmath.mpf(rate)
        for i in range(n):
            both[i, i] -= mpmath.mpf(killed)
            both[i, n + i] = 1
        start = mpmath.matrix([[*map(mpmath.mpf, self.start), *[0] * n]])
        row = start * mpmath.expm(both * mpmath.mpf(time))
        return [row[i] for i in range(n)], [row[n + i] for i in range(n)]

    def settled(self) -> list:
        """The long-run probability of each state."""
        n = self.size
        rates = mpmath.zeros(n)
        for (i, j), rate in self.rates.items():
            rates[i, j] += mpmath.mpf(rate)
            rates[i, i] -= mpmath.mpf(rate)
        start = mpmath.matrix([[*map(mpmath.mpf, self.start)]])
        row = start * mpmath.expm(rates * FOR_EVER)
        return [row[i] for i in range(n)]

    def for_ever(self, killed: float) -> list:
        """``followed``'s mean times, without end."""
        rates = mpmath.eye(self.size) * mpmath.mpf(killed)
        for (i, j), rate in self.rates.items():
            rates[j, i] -= mpmath.mpf(rate)
            rates[i, i] += mpmath.mpf(rate)
        found = mpmath.lu_solve(rates, mpmath.matrix(self.start))
        return list(found)

    def before_failure(self):
        """The mean time in each up state that it can be in before the
        first failure."""
        up = sorted(reached(self, begun(self), self.up))
        rates = mpmath.zeros(len(up))
        for (i, j), rate in self.rates.items():
            if i in up:
                rates[up.index(i), up.index(i)] += mpmath.mpf(rate)
                if j in up:
                    rates[up.index(j), up.index(i)] -= mpmath.mpf(rate)
        start = mpmath.matrix([self.start[i] for i in up])
        return list(mpmath.lu_solve(rates, start))

    # What the time in each state comes to.

    def working(self, spent) -> Any:
        return sum(spent[i] for i in self.up)

    def failed(self, spent) -> Any:
        return sum(p for i, p in enumerate(spent) if i not in self.up)

    def failures(self, spent) -> Any:
        return sum(
            spent[i] * mpmath.mpf(rate)
            for (i, j), rate in self.rates.items()
            if i in self.up and j not in self.up
        )

    def cost(self, spent, size=False) -> Any:
        """What it costs, or with ``size`` the sum of the parts' sizes."""
        sized = abs if size else (lambda part: part)
        return sum(
            sized(spent[i] * mpmath.mpf(each)) for i, each in self.each.items()
        ) + sum(
            sized(spent[i] * mpmath.mpf(self.rates[i, j]) * mpmath.mpf(every))
            for (i, j), every in self.every.items()
        )

    def by_level(self, spent) -> Dict[float, float]:
        return {
            level: float(
                sum(p for p, given in zip(spent, self.level) if given == level)
            )
            for level in sorted(set(self.level))
        }

    def moved(self, move: Move, by) -> "States":
        """It with one rate moved, as exactly as its digits go."""
        rates = {**self.rates, move: mpmath.mpf(self.rates[move]) + by}
        return replace(self, rates=rates)


def floats(values) -> np.ndarray:
    return np.array([float(value) for value in values])


def shares_at(levels, distribution) -> np.ndarray:
    """What a ``CapacityDistribution`` gives each of the ``levels`` (one it
    leaves out has nothing)."""
    given = dict(zip(distribution.levels, distribution.probabilities))
    return np.array([given.get(level, 0.0) for level in levels])


def every_result(system: States, times, window, killed, move: Move):
    """The answers of every method, in the long run, at the ``times``, over
    the ``window``, discounted at the rate ``killed`` and moved by the rate
    of one ``move``."""
    model = system.model()
    up, down = system.working, system.failed
    levels = sorted(set(system.level))

    # In the long run.
    steady = system.settled()
    often = system.failures(steady)
    yield Answer(
        SAID + "steady_state",
        lambda: list(model.steady_state().values()),
        floats(steady),
    )
    yield Answer(
        SAID + "mean_availability", model.mean_availability, up(steady)
    )
    yield Answer(
        SAID + "mean_unavailability", model.mean_unavailability, down(steady)
    )
    yield Answer(
        SAID + "system_failure_frequency",
        model.system_failure_frequency,
        float(often),
    )
    yield Answer(
        SAID + "capacity_distribution probabilities",
        lambda: shares_at(levels, model.capacity_distribution()),
        list(system.by_level(steady).values()),
    )
    yield Answer(
        SAID + "expected_cost_rate",
        model.expected_cost_rate,
        float(system.cost(steady)),
        size=float(system.cost(steady, size=True)),
    )
    if len(endings(system)) == 1 and often > mpmath.mpf(10) ** -60:
        # It goes on failing (what is less is a chain that has ended).
        for name, right in (
            ("vesely_rate", often / up(steady)),
            ("mean_time_between_failures", 1 / often),
            ("mean_up_time", up(steady) / often),
            ("mean_down_time", down(steady) / often),
        ):
            yield Answer(SAID + name, getattr(model, name), float(right))

    # At times.
    at = [system.followed(time)[0] for time in times]
    first = [
        system.followed(
            time, ends=[i for i in range(system.size) if i not in system.up]
        )[0]
        for time in times
    ]
    for name, right in (
        ("point_availability", map(up, at)),
        ("point_unavailability", map(down, at)),
        ("failure_frequency", map(system.failures, at)),
        ("first_failure_sf", map(up, first)),
        ("first_failure_ff", map(down, first)),
    ):
        yield Answer(
            SAID + name,
            lambda name=name: getattr(model, name)(times),
            floats(right),
        )
    # (Given that it is up, which is known while a float can hold how likely
    # that is.)
    likely = [i for i, p in enumerate(at) if up(p) > 1e-300]
    yield Answer(
        SAID + "vesely_rate",
        lambda: model.vesely_rate([times[i] for i in likely]),
        floats(system.failures(at[i]) / up(at[i]) for i in likely),
    )
    yield Answer(
        SAID + "state_probabilities",
        lambda: list(model.state_probabilities(times).values()),
        np.array([floats(p) for p in at]).T,
    )
    yield Answer(
        SAID + "point_capacity probabilities",
        lambda: shares_at(levels, model.point_capacity(times[-1])),
        list(system.by_level(at[-1]).values()),
    )

    # Over a window.
    spent = system.followed(window)[1]
    share = [time / mpmath.mpf(window) for time in spent]
    visits = lambda: model.expected_visits(window)  # noqa: E731
    yield Answer(
        SAID + "expected_visits time",
        lambda: list(visits().time.values()),
        floats(spent),
    )
    yield Answer(
        SAID + "expected_visits moves",
        lambda: list(visits().moves.values()),
        floats(spent[i] * rate for (i, _), rate in system.rates.items()),
    )
    yield Answer(
        SAID + "expected_visits visits",
        lambda: list(visits().visits.values()),
        floats(
            sum(
                spent[i] * mpmath.mpf(rate)
                for (i, j), rate in system.rates.items()
                if j == state
            )
            for state in range(system.size)
        ),
    )
    for name, right in (
        ("mission_availability", up(share)),
        ("mission_unavailability", down(share)),
        ("expected_failures", system.failures(spent)),
    ):
        yield Answer(
            SAID + name,
            lambda name=name: getattr(model, name)(window),
            float(right),
        )
    yield Answer(
        SAID + "mission_capacity probabilities",
        lambda: shares_at(levels, model.mission_capacity(window)),
        list(system.by_level(share).values()),
    )
    for length, rate, time in (
        (window, 0.0, spent),
        (window, killed, system.followed(window, killed)[1]),
        (math.inf, killed, system.for_ever(killed)),
    ):
        yield Answer(
            SAID + "expected_cost mean",
            lambda length=length, rate=rate: model.expected_cost(
                length, discount_rate=rate
            ).mean,
            float(system.cost(time)),
            size=float(system.cost(time, size=True)),
        )

    # The first failure, if it is sure to come.
    if sure_to_fail(system):
        yield Answer(
            SAID + "mean_time_to_first_failure",
            model.mean_time_to_first_failure,
            float(sum(system.before_failure())),
        )

    # How far each moves with a rate, by differences a 1e-30th of it wide,
    # which the digits kept leave exact; for as much as the rate, so that
    # it is in the units of what is moved.
    rate = system.rates[move]
    step = mpmath.mpf(rate) / 10**30
    either = system.moved(move, step), system.moved(move, -step)

    def slope(value) -> tuple:
        """And what it is measured by."""
        above, below = map(value, either)
        right = float((above - below) / (2 * step) * rate)
        return right, slopes_beside(right, float(value(system)))

    asked = {
        "availability": lambda s, time: s.working(time),
        "failure_frequency": lambda s, time: s.failures(time),
        "cost_rate": lambda s, time: s.cost(time),
    }
    for of, value in asked.items():
        for options, spent_by in (
            ({}, lambda s: s.settled()),
            ({"x": times[-1]}, lambda s: s.followed(times[-1])[0]),
            (
                {"window": window},
                lambda s: [
                    time / mpmath.mpf(window) for time in s.followed(window)[1]
                ],
            ),
        ):
            yield Answer(
                SAID + "parameter_sensitivity",
                lambda of=of, options=options: rate
                * model.parameter_sensitivity(of=of, **options)[move]["rate"],
                *slope(lambda s: value(s, spent_by(s))),
            )
    if sure_to_fail(system):
        yield Answer(
            SAID + "parameter_sensitivity",
            lambda: rate
            * model.parameter_sensitivity(of="mean_time_to_first_failure")[
                move
            ]["rate"],
            *slope(lambda s: sum(s.before_failure())),
        )
    ends = replace(
        system, rates={**system.rates, move: 0.9 * system.rates[move]}
    ), replace(system, rates={**system.rates, move: 1.1 * system.rates[move]})
    yield Answer(
        SAID + "tornado rows",
        lambda: [
            [row.value_low, row.value_high]
            for row in model.tornado(window=window).rows
            if row.key == move
        ],
        [[float(up(s.followed(window)[1]) / window) for s in ends]],
    )


def reached(system: States, states, among) -> set:
    """The states it can come to from ``states`` through those ``among``,
    all included."""
    found = {state for state in states if state in among}
    ahead = list(found)
    while ahead:
        here = ahead.pop()
        for i, j in system.rates:
            if i == here and j in among and j not in found:
                found.add(j)
                ahead.append(j)
    return found


def begun(system: States) -> List[int]:
    return [i for i, p in enumerate(system.start) if p > 0]


def endings(system: States) -> set:
    """The sets of states that it may come to and cannot leave."""
    every = range(system.size)
    comes_to = {i: frozenset(reached(system, [i], every)) for i in every}
    return {
        comes_to[i]
        for i in reached(system, begun(system), every)
        if all(i in comes_to[j] for j in comes_to[i])
    }


def sure_to_fail(system: States) -> bool:
    """Whether every up state it can be in before it first fails has a way
    to a down one."""
    return all(
        any(
            i in there and j not in system.up
            for there in [reached(system, [state], system.up)]
            for i, j in system.rates
        )
        for state in reached(system, begun(system), system.up)
    )


@drawn(HOW)
def any_states(rng):
    """A system of two to five states, any of them with a way to any other:
    some up, some with no way out, some costing and some earning."""
    size = int(rng.integers(2, 6))
    scale = 10 ** rng.uniform(-4, 2)
    rates = {
        (i, j): scale * 10 ** rng.uniform(-5, 0)
        for i in range(size)
        for j in range(size)
        if i != j and rng.random() < 0.55
    }
    if not rates:
        rates = {(0, 1): scale}
    level = [
        float(rng.integers(1, 4)) if i == 0 or rng.random() < 0.5 else 0.0
        for i in range(size)
    ]
    start = [1.0] + [0.0] * (size - 1)
    if rng.random() < 0.3:
        start = list(rng.dirichlet(np.ones(size)))
    system = States(rates, level, start)
    moves = list(rates)
    system.each = {
        i: float(rng.uniform(-5, 20)) for i in range(size) if i % 2 == 0
    }
    system.every = {moves[int(rng.integers(len(moves)))]: 100.0}
    slowest, fastest = min(rates.values()), max(rates.values())
    times = [
        0.0,
        10 ** rng.uniform(-4, 0) / fastest,
        10 ** rng.uniform(-2, 2) / slowest,
    ]
    window = 10 ** rng.uniform(-2, 2) / slowest
    killed = slowest * 10 ** rng.uniform(-2, 1)
    move = moves[int(rng.integers(len(moves)))]
    with mpmath.workdps(DIGITS):
        yield from every_result(system, times, window, killed, move)


@problem(
    'published: ReliaSoft, "Markov Diagrams", System Analysis Reference '
    "(help.reliasoft.com, 2025), its two-generator example; each value a "
    "closed form that rounds to what it prints"
)
def two_generators():
    """Two generators that fail every 2,000 h and take 200 h to repair, with
    a repair team each, over 20,000 h: the share of time with both, one and
    neither (printed: 82.8%, 16.4%, 0.8%), and with no way back from
    neither, the chance of each at the end (18.0%, 3.3%, 78.7%)."""
    lam, mu, end = 1 / 2000, 1 / 200, 20000.0
    states = ["both", "one", "none"]
    rates = {
        ("both", "one"): 2 * lam,
        ("one", "both"): mu,
        ("one", "none"): lam,
        ("none", "one"): 2 * mu,
    }
    model = MarkovModel(states, rates, up=states[:2])
    # Each is down with q (1 - exp(-s t)) of the time: the mean of that and
    # of its square.
    s = lam + mu
    q = lam / s
    one = q * (1 - -math.expm1(-s * end) / (s * end))
    two = q**2 * (
        1
        + 2 * math.expm1(-s * end) / (s * end)
        - math.expm1(-2 * s * end) / (2 * s * end)
    )
    shares = [1 - 2 * one + two, 2 * (one - two), two]
    assert [round(100 * share, 1) for share in shares] == [82.8, 16.4, 0.8]
    yield Answer(
        SAID + "expected_visits time",
        lambda: list(model.expected_visits(end).time.values()),
        [share * end for share in shares],
    )
    yield Answer(
        SAID + "mission_unavailability",
        lambda: model.mission_unavailability(end),
        two,
    )
    # With no way back: the two states up are one pair of equations, whose
    # roots are the two rates it settles at.
    del rates["none", "one"]
    ends = MarkovModel(states, rates, up=states[:2])
    total = 3 * lam + mu
    root = math.sqrt(total**2 - 8 * lam**2)
    fast, slow = (total + root) / 2, (total - root) / 2
    gone = math.exp(-slow * end), math.exp(-fast * end)
    both = ((lam + mu - slow) * gone[0] - (lam + mu - fast) * gone[1]) / root
    single = 2 * lam * (gone[0] - gone[1]) / root
    chances = [both, single, 1 - both - single]
    assert [round(100 * p, 1) for p in chances] == [18.0, 3.3, 78.7]
    yield Answer(
        SAID + "state_probabilities",
        lambda: list(ends.state_probabilities(end).values()),
        chances,
    )


@problem(
    "published: R. W. Butler and S. C. Johnson, Techniques for Modeling the "
    "Reliability of Fault-Tolerant Systems With the Markov State-Space "
    "Approach, NASA RP-1348, 1995, Figure 23 and the table on page 28; each "
    "value a closed form within the bounds printed"
)
def a_triad_that_may_not_recover():
    """Three computers that fail at 1e-4 an hour each, the first failure
    recovered from with probability C, over a flight of 10 h: the chance
    that the system fails, for four C."""
    lam, flight = 1e-4, 10.0
    printed = {
        0.9: (3.02245e-04, 3.02700e-04),
        0.95: (1.52620e-04, 1.52850e-04),
        0.99: (3.29200e-05, 3.29700e-05),
        1.0: (2.99500e-06, 3.00000e-06),
    }
    for covered, (low, high) in printed.items():
        rates = {(3, 2): 3 * covered * lam, (2, 1): 2 * lam}
        if covered < 1:
            rates[3, 0] = 3 * (1 - covered) * lam
        model = MarkovModel(
            [3, 2, 1, 0][: 4 if covered < 1 else 3], rates, up=[3, 2]
        )
        a = lam * flight
        right = -(1 - covered) * math.expm1(-3 * a) + covered * (
            1 + 2 * math.exp(-3 * a) - 3 * math.exp(-2 * a)
        )
        assert low * (1 - 2e-6) <= right <= high
        yield Answer(
            SAID + "first_failure_ff",
            lambda model=model: model.first_failure_ff(flight),
            right,
        )


@problem("closed form")
def one_of_two():
    """One element of two needed, alike, and either a repair team each (IEC
    61165's one-out-of-two system) or one team for both: how often it fails,
    how long it is up and down, and the mean time until it first fails."""
    for lam, mu in ((1e-3, 0.1), (1e-6, 0.125), (0.02, 0.01)):
        for teams in (2, 1):
            model = MarkovModel(
                ["both", "one", "none"],
                {
                    ("both", "one"): 2 * lam,
                    ("one", "both"): mu,
                    ("one", "none"): lam,
                    ("none", "one"): teams * mu,
                },
                up=["both", "one"],
            )
            a = lam / mu
            each = [1.0, 2 * a, 2 * a**2 / teams]
            often = 2 * a / sum(each) * lam
            for name, right in (
                ("steady_state", [weight / sum(each) for weight in each]),
                ("mean_unavailability", each[2] / sum(each)),
                ("system_failure_frequency", often),
                ("mean_time_between_failures", 1 / often),
                ("mean_up_time", (1 + 2 * a) / (2 * a * lam)),
                ("mean_down_time", 1 / (teams * mu)),
                ("vesely_rate", 2 * a * lam / (1 + 2 * a)),
                ("mean_time_to_first_failure", (3 * lam + mu) / (2 * lam**2)),
            ):

                def given(name=name, model=model):
                    value = getattr(model, name)()
                    return (
                        list(value.values())
                        if name == "steady_state"
                        else value
                    )

                yield Answer(SAID + name, given, right)


# Components that need others, or wear faster without them.

BY_STATES = (
    "the chain of the parts' states, each followed by the guide's rules "
    "written out"
)


@drawn(BY_STATES)
def parts_that_need_others(rng):
    """A small repaired system, some of whose parts run on, stop or fail
    for want of others, with a crew each or some between them: every exact
    value, over up to a hundred of the longest of their lives, each life
    from one of its part's repairs to 100,000."""
    yield from every_exact_value(tied.draw(rng, 5), rng)


@drawn(BY_STATES)
def parts_that_wear_faster_without_others(rng):
    """The same systems, the lives of some parts running from a third of
    their speed to ten times as fast while others are out."""
    yield from every_exact_value(tied.loaded(tied.draw(rng, 5), rng), rng)


def every_exact_value(plant, rng):
    rbd = plant.rbd(tied.prices(plant), downtime_cost_rate=tied.AN_HOUR)
    longest = max(1 / part.fails for part in plant.parts.values())
    step = longest / 1000
    times = drawn_times(rng, 100 * longest, step)
    yield from tied.long_run(plant, rbd)
    yield from tied.over_time(plant, rbd, times, step)


@drawn("each state of the parts counted, their lives worked out apart")
def unrepaired_parts_that_need_others(rng):
    """The same systems of parts that are not repaired, their lives of any
    kind."""
    plant = tied.draw(rng)
    lives = {name: unrepaired.a_life(rng) for name in plant.names}
    counted = unrepaired.Counted(plant.names, plant.works)
    rbd = NonRepairableRBD(
        plant.edges,
        {name: life.model() for name, life in lives.items()}
        | dict.fromkeys(plant.votes, PerfectReliability),
        k=plant.votes or None,
        input_node="in",
        output_node="out",
        dependencies=[
            FunctionalDependency(
                list(need.triggers), need.dependents, need.effect, need.k
            )
            for need in plant.needs
        ],
    )
    longest = max(each.mean for each in lives.values())
    t = unrepaired.drawn_times(rng, longest)

    def each(t):
        """The parts' chances of lasting past ``t`` and of failing by it."""
        return (
            {name: life.lasts(t) for name, life in lives.items()},
            {name: life.fails(t) for name, life in lives.items()},
        )

    works, fails = counted.chances(*each(t))
    said = "NonRepairableRBD."
    yield Answer(said + "sf", lambda: rbd.sf(t), works)
    yield Answer(said + "ff", lambda: rbd.ff(t), fails)
    critical = counted.birnbaum(*each(t))
    yield Answer(
        said + "birnbaum_importance",
        diagrams.rows(plant.names, rbd.birnbaum_importance, t),
        [critical[name] for name in plant.names],
    )

    def densities(t):
        """What each part brings to the density."""
        critical = counted.birnbaum(*each(t))
        return np.array(
            [critical[n] * life.density(t) for n, life in lives.items()]
        )

    later = t[t > 0]
    yield Answer(
        said + "df",
        lambda: later * rbd.df(later),
        later * densities(later).sum(0),
    )
    yield Answer(
        said + "df at 0",
        lambda: longest * rbd.df(0.0),
        longest * sum(map(just_after_0, densities(longest * SOON))),
    )


#: Two times next to 0, as shares of a life.
SOON = np.array([1e-150, 1e-300])


def just_after_0(values) -> float:
    """What a part's density comes to as the time falls to 0, from its
    ``values`` at the times of ``SOON``, where it goes as a power of the
    time: a number, or nothing, or infinity where it grows without end."""
    later, sooner = values
    if abs(sooner - later) <= 1e-6 * later:
        return sooner
    return math.inf if sooner > later else 0.0


@drawn(BY_STATES + "; each estimate held to its own standard error")
def simulated_parts_that_need_others(rng):
    """Those systems with lives and repairs that are not exponential, some
    parts dead on arrival or never failing, from new or with some down:
    the time up, the costs and the first failure, simulated."""
    yield from simulated(tied.draw, rng)


@drawn(BY_STATES + "; each estimate held to its own standard error")
def simulated_parts_that_wear_faster_without_others(rng):
    """And those whose lives run faster or slower while others are out."""
    yield from simulated(lambda rng: tied.loaded(tied.draw(rng), rng), rng)


def simulated(draw, rng):
    """What is simulated of a plant that ``draw`` gives, generalised."""
    stages = math.inf
    while stages > 400:  # Few enough for the chain of them all.
        plant = tied.generalised(draw(rng), rng)
        parts = plant.parts.values()
        stages = math.prod(part.stages + part.mending for part in parts)
    end = float(rng.uniform(1.0, 3.0))
    end /= max(part.fails / part.stages for part in parts)
    slow = [n for n in plant.names if plant.parts[n].mends < math.inf]
    down = tuple(slow[: rng.integers(0, 2)])
    states = plant.chain(down)
    at = states.follow([1000], end / 1000)

    def count(name):
        return at.count(name)[0]

    rbd = plant.rbd(tied.prices(plant), downtime_cost_rate=tied.AN_HOUR)
    runs = 500
    given = {
        "mc_samples": runs,
        "seed": int(rng.integers(2**31)),
        "state": tied.state(down),
    }
    run = rbd.availability(end, control_variate=False, **given)
    # (A system may fail often for no time, and seldom for long: no run that
    # sees none of those can say how far off its time down may be.)
    if count("system down") and often(
        runs * as_events(states, "system down", end)
    ):
        yield estimated(
            "RepairableRBD.availability mean_availability_interval",
            run.mean_availability_interval(),
            1 - count("system down") / end,
        )
    if often(runs * sum(count(("failures", n)) for n in plant.names)):
        yield estimated(
            "RepairableRBD.cost mean_interval",
            run.cost.mean_interval(),
            tied.paid(plant, count),
        )
    first = plant.until_failure(down).follow([500], end / 1000)
    lasts = first.probability(lambda state: state is not None)[0]
    if often(runs * min(lasts, 1 - lasts)):
        yield Answer(
            "RepairableRBD.first_failure_sf simulate",
            lambda: rbd.first_failure_sf(end / 2, method="simulate", **given),
            lasts,
            standard_error=math.sqrt(lasts * (1 - lasts) / runs),
        )


@dataclass(frozen=True)
class SharedLoad:
    """Two units, either of which is enough and neither repaired: when one
    fails, the life of the other runs so many times as fast from then on
    (``faster``, of the first and of the second)."""

    lives: Tuple[unrepaired.Life, unrepaired.Life]
    faster: Tuple[float, float]

    def _over(self, t: float, then) -> float:
        """The integral until ``t`` over when the first of them fails: the
        density of that by ``then``, of the other life, its age when it is
        left alone and that it comes to by ``t``."""

        def found(x):
            return sum(
                first.density(x) * then(other, x, x + faster * (t - x))
                for first, other, faster in self._each_first()
            )

        marks = {0.0, t}
        for first, other, faster in self._each_first():
            marks |= first.bends | other.bends
            if faster != 1.0:
                # When the other comes to its bend just by t.
                marks |= {(x - faster * t) / (1 - faster) for x in other.bends}
        inside = [x for x in marks if 0.0 <= x <= t]
        return float(unrepaired.area(found, inside, ends=True))

    def _each_first(self):
        """The unit that fails first, the other, and how fast that runs."""
        return zip(self.lives, self.lives[::-1], self.faster[::-1])

    def fails(self, t: float) -> float:
        """The chance that both have failed by ``t``."""

        def ends(other, since, by):
            # By whichever of the two chances is the less.
            late = other.fails(by) > 0.5
            left = other.lasts(since) - other.lasts(by)
            return np.where(late, left, other.fails(by) - other.fails(since))

        return self._over(t, ends)

    def lasts(self, t: float) -> float:
        """The chance that one of them still runs at ``t``."""
        both = math.prod(float(life.lasts(t)) for life in self.lives)
        return both + self._over(t, lambda other, _, by: other.lasts(by))

    def mean(self) -> float:
        """The mean time until both have failed: until the first has, and
        what the other then lasts."""
        if any(life.never for life in self.lives):
            return math.inf

        def found(x):
            return self.lives[0].lasts(x) * self.lives[1].lasts(x) + sum(
                first.density(x) * other.ahead(x) / faster
                for first, other, faster in self._each_first()
            )

        return float(unrepaired.area(found, unrepaired.pieces(*self.lives)))

    def rbd(self, t: float) -> RepairableRBD:
        """The two as components whose repairs take a thousand million
        times as long as ``t``."""
        mended = surv.Exponential.from_params([1e-9 / t])
        return RepairableRBD(
            [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")],
            {
                name: {"reliability": life.model(), "repairability": mended}
                for name, life in zip("ab", self.lives)
            },
            dependencies=[
                Cascade("b", ["a"], self.faster[0]),
                Cascade("a", ["b"], self.faster[1]),
            ],
        )


@drawn("integrated over when the first of them fails, by quadrature")
def two_that_share_a_load(rng):
    """Two units, one of any life and one that fails at random, whose
    survivor's life runs from a third of its speed to ten times as fast: how
    long until both have failed."""
    life = replace(unrepaired.a_life(rng), at_once=0.0)
    rate = 1 / (life.mean * 10.0 ** rng.uniform(-1.0, 1.0))
    lives = [life, unrepaired.Life("exponential", (rate,))]
    rng.shuffle(lives)
    faster = 10.0 ** rng.uniform(-0.5, 1.0, 2)
    pair = SharedLoad(tuple(lives), tuple(faster.tolist()))
    longest = max(life.mean for life in lives)
    (t,) = unrepaired.drawn_times(rng, longest, 1, 1e-2, 10.0)
    rbd = pair.rbd(1e3 * t)

    def given():
        lasts = rbd.first_failure_sf(t)
        return [lasts, 1.0 - lasts]

    yield Answer(
        "RepairableRBD.first_failure_sf",
        given,
        [pair.lasts(t), pair.fails(t)],
    )
    yield Answer(
        "RepairableRBD.mean_time_to_first_failure",
        rbd.mean_time_to_first_failure,
        pair.mean(),
    )


@problem(
    "published: ReliaSoft, System Analysis Reference, Time-Dependent System "
    "Reliability (Analytical), Load Sharing, and Additional Information on "
    "Load Sharing; each value the integral over when the first unit fails, "
    "to a digit in the last place that they print"
)
def two_published_loads():
    """Two pairs of units that share a load, their lives Weibull and going
    with the load: one carries a quarter and three quarters of it, whose
    lives are as long as a whole load's over their shares; and the other
    half each, lives that go with the load to the power 3.4226."""
    whole = [(1000, 1.5), (2000, 2.0)]
    shares = [0.25, 0.75]
    quarter = SharedLoad(
        tuple(
            unrepaired.Life("weibull", (scale / share, shape))
            for (scale, shape), share in zip(whole, shares)
        ),
        (1 / shares[0], 1 / shares[1]),
    )
    half = unrepaired.Life("weibull", (1 / (3.2387e-7 * 4**3.4226), 1.9239))
    halves = SharedLoad((half, half), (2**3.4226,) * 2)
    for pair, t, printed in (quarter, 1500, 0.8569), (halves, 8760, 0.8567):
        right = pair.lasts(t)
        assert abs(right - printed) < 1.5e-4
        yield Answer(
            "RepairableRBD.first_failure_sf",
            lambda pair=pair, t=t: pair.rbd(t).first_failure_sf(t),
            right,
        )


#: Table 1 of ``ten_that_stop_together``'s paper, a subsystem a row: its
#: units, how many of them it needs, a running unit's mean life, the share
#: of its failure rate that a spare has, and the subsystem's mean repair
#: (hours).
SUBSYSTEMS = [
    (5, 2, 1000, 0.2, 30),
    (4, 1, 900, 0.4, 30),
    (7, 3, 800, 0.3, 25),
    (2, 1, 2000, 0.8, 60),
    (3, 1, 750, 0.7, 50),
    (4, 2, 500, 0.6, 25),
    (6, 2, 1000, 0.4, 20),
    (3, 1, 600, 0.1, 35),
    (8, 3, 700, 0.2, 30),
    (6, 1, 500, 0.1, 20),
]
#: And its table 2: of some of them in series, the availability, the
#: failures an hour and the mean times up and down.
IN_SERIES = {
    (1, 2, 3, 4, 5): (0.9058, 0.002583, 350.7, 36.49),
    (6, 7, 8, 9, 10): (0.9036, 0.003659, 247.0, 26.35),
    (1, 3, 5, 7, 9): (0.9025, 0.003144, 287.0, 31.00),
    (2, 4, 6, 8, 10): (0.9068, 0.003098, 292.7, 30.07),
    (1, 2, 3, 5, 7, 10): (0.9061, 0.003149, 287.8, 29.83),
    (2, 3, 4, 7, 8, 9, 10): (0.8939, 0.003571, 250.3, 29.70),
    tuple(range(1, 11)): (0.8259, 0.005699, 144.9, 30.54),
}


@problem(
    "published: Y. Wang, L. Guo, M. Wen and Y. Yang, Availability analysis "
    "for a multi-component system with different k-out-of-n:G warm standby "
    "subsystems subject to suspended animation, Eksploatacja i Niezawodnosc "
    "21(2), 2019, pages 289-300, tables 1 and 2; each value a closed form "
    "(equations 1 and 27, the first Barlow and Proschan's of 1973) that "
    "rounds to what it prints"
)
def ten_that_stop_together():
    """Ten subsystems in series, and some of them, each of which stops
    while another is down: the availability is ``1 / (1 + sum(MTTR /
    MTTF))``, whatever the lives, and a mean time up the reciprocal of the
    sum of their failure rates. A subsystem of ``k`` of ``n`` units, its
    spares warm, lasts the sum of the mean times to each of its units'
    failures that it can bear, and one more."""
    for some, printed in IN_SERIES.items():
        rates, repairs = [], []
        for number in some:
            n, k, life, share, repair = SUBSYSTEMS[number - 1]
            spares = range(n - k + 1)
            rates.append(1 / sum(life / (k + share * i) for i in spares))
            repairs.append(repair)
        a = 1 / (1 + math.fsum(r * f for r, f in zip(repairs, rates)))
        up = 1 / math.fsum(rates)
        right = [a, a / up, up, (1 - a) / a * up]
        rounded = [round(v, d) for v, d in zip(right, (4, 6, 1, 2))]
        assert rounded == list(printed)
        names = [f"subsystem {number}" for number in some]
        rbd = RepairableRBD(
            list(zip(["in", *names], [*names, "out"])),
            {
                name: {
                    "reliability": surv.Exponential.from_params([rate]),
                    "repairability": surv.Exponential.from_params(
                        [1 / repair]
                    ),
                }
                for name, rate, repair in zip(names, rates, repairs)
            },
            dependencies=[
                FunctionalDependency([n for n in names if n != name], [name])
                for name in names
            ],
        )
        for name, value in zip(
            (
                "mean_availability",
                "system_failure_frequency",
                "mean_up_time",
                "mean_down_time",
            ),
            right,
        ):
            yield Answer(f"RepairableRBD.{name}", getattr(rbd, name), value)


@problem(
    "published: NASA, Fault Tree Handbook with Aerospace Applications, "
    "version 1.1, August 2002, section 13.1 (Figure 13-4), at the rates of "
    "section 13.2 (page 148); its units counted by hand, as the value it "
    "prints has failures that are not covered in it too"
)
def a_memory_and_its_interfaces():
    """Five memories of which three are needed, two of them on each of two
    interface units and one on either, over 100 h."""
    p, q = math.exp(-6e-5 * 100), -math.expm1(-6e-5 * 100)
    unit, lost = math.exp(-5e-5 * 100), -math.expm1(-5e-5 * 100)
    two = sum(math.comb(5, i) * p**i * q ** (5 - i) for i in range(3))
    one = q * (1 + p + p**2)
    fails = unit**2 * two + 2 * unit * lost * one + lost**2
    memories = [f"M{i}" for i in range(1, 6)]
    rbd = NonRepairableRBD(
        [("in", m) for m in memories] + [(m, "out") for m in memories],
        {
            **dict.fromkeys(memories, surv.Exponential.from_params([6e-5])),
            **dict.fromkeys(
                ["U1", "U2"], surv.Exponential.from_params([5e-5])
            ),
        },
        k={"out": 3},
        dependencies=[
            FunctionalDependency("U1", ["M1", "M2"]),
            FunctionalDependency("U2", ["M4", "M5"]),
            FunctionalDependency(["U1", "U2"], ["M3"], k=1),
        ],
    )
    yield Answer("NonRepairableRBD.ff", lambda: rbd.ff(100.0), fails)
    yield Answer("NonRepairableRBD.sf", lambda: rbd.sf(100.0), 1 - fails)


# How long until systems of units of any lives and repairs first fail.


def with_stages_unsaid(rng, most=400) -> Tuple[tied.Plant, dict, tuple]:
    """One of those systems, its parts' lives and repairs of one to three
    stages and a share of the repairs of a third of them over at once, of at
    ``most`` so many states; what its parts are given as, a mixture of two
    that are the same, which says nothing of the stages; and the parts that
    are down, one or none."""
    states = math.inf
    while states > most:  # Few enough for the chain of them all.
        plant = tied.draw(rng)
        if rng.random() < 0.5:
            plant = tied.loaded(plant, rng)
        plant = tied.generalised(plant, rng)
        parts = {
            name: replace(
                part,
                dead=0.0,
                at_once=(
                    float(rng.uniform(0.01, 0.6))
                    if part.mends < math.inf and rng.random() < 1 / 3
                    else 0.0
                ),
            )
            for name, part in plant.parts.items()
        }
        plant = replace(plant, parts=parts)
        states = math.prod(p.stages + p.mending for p in parts.values())

    def unsaid(rate, stages):
        return surv.MixtureModel.from_params(
            surv.Gamma, [[stages, rate]] * 2, [0.5, 0.5]
        )

    # (One that may never fail has none that are found as it is.)
    specs: Dict[Any, dict] = {name: {} for name in parts}
    for name, part in parts.items():
        if not part.sound:
            specs[name]["reliability"] = unsaid(part.fails, part.stages)
        if part.mends < math.inf and not part.at_once:
            specs[name]["repairability"] = unsaid(part.mends, part.mending)
    slow = [n for n in plant.names if parts[n].mends < math.inf]
    return plant, specs, tuple(slow[: rng.integers(0, 2)])


@drawn(BY_STATES + "; the diagram is not told that they have stages")
def first_failure_of_lives_with_stages_unsaid(rng):
    """Those systems, their parts' lives and repairs not exponential: how
    long until the system first fails, from new or with a part down."""
    plant, specs, down = with_stages_unsaid(rng)
    rbd, parts = plant.rbd(specs), plant.parts
    longest = max(part.stages / part.fails for part in parts.values())
    step = longest / 1000
    times = drawn_times(rng, 100 * longest, step)
    first = plant.until_failure(down).follow(times, step)
    given = {"state": tied.state(down)}
    t = np.asarray(times) * step
    yield Answer(
        "RepairableRBD.first_failure_sf",
        lambda: rbd.first_failure_sf(t, **given),
        first.probability(lambda state: state is not None),
    )
    yield Answer(
        "RepairableRBD.first_failure_sf failed",
        lambda: 1.0 - rbd.first_failure_sf(t, **given),
        first.probability(lambda state: state is None),
    )
    if not any(part.sound for part in parts.values()):
        yield Answer(
            "RepairableRBD.mean_time_to_first_failure",
            lambda: rbd.mean_time_to_first_failure(**given),
            plant.mean_until_failure(down),
        )


@drawn(BY_STATES + "; the diagram is not told that they have stages")
def parts_that_wear_and_need_others(rng):
    """Those systems: what they say in the long run and over time, over up
    to fifty of the longest of their lives."""
    plant, specs, down = with_stages_unsaid(rng, 150)
    priced = {
        name: {**specs[name], **given}
        for name, given in tied.prices(plant).items()
    }
    rbd = plant.rbd(priced, downtime_cost_rate=tied.AN_HOUR)
    longest = max(p.stages / p.fails for p in plant.parts.values())
    step = longest / 1000
    times = drawn_times(rng, 50 * longest, step)
    if not down:
        yield from tied.long_run(plant, rbd)
    yield from tied.over_time(plant, rbd, times, step, down)


@dataclass(frozen=True)
class Fixed:
    """A repair that takes as ``long`` each time."""

    long: float

    def model(self):
        return surv.ExactEventTime.from_params([self.long])

    def aged(self, age: float) -> "Fixed":
        return Fixed(self.long - age)


def a_repair(rng, mean: float):
    """A repair of the ``mean``, of any spread in the range."""
    spread = within(rng, "spread of a repair or a task")
    if spread == 0.0:
        return Fixed(mean)
    if spread < 0.1:
        return unrepaired.Life("gamma", (spread**-2, spread**-2 / mean))
    return unrepaired.a_life(rng, mean, plain=True)


@dataclass(frozen=True)
class BesideOneAtRandom:
    """Two units, either of which is enough, each repaired on its own: one
    of any ``life`` and any ``repair``, and one that ``fails`` and ``mends``
    at constant rates. So whenever the first is back while the other is up,
    all is as when both were new; and the transforms of the times until
    then, and until both are down, give those of the first failure. At the
    start the other is up, and the first has run (or been in repair, if
    ``mending``) for so long as ``begun``."""

    life: unrepaired.Life
    repair: Any
    fails: float
    mends: float
    begun: float = 0.0
    mending: bool = False

    def _over(self, time, what, marks):
        """The mean of ``what`` (a row for each of an array of times) over a
        life or a repair."""
        if isinstance(time, Fixed):
            return what(np.array([time.long]))[0]
        ends = unrepaired.pieces(time)
        marks = [x for x in (*marks, time.mean) if x < ends[-1]]
        return unrepaired.area(
            lambda x: (time.density(x) * what(x).T).T, [*ends, *marks], True
        )

    def _mended(self, s, repair, marks) -> tuple:
        """From a ``repair`` of the first with the other up, transforms at
        each ``s``: of the density of both being down, of that of all being
        as new, and of the chance that neither has come."""
        rate = s + self.fails
        busy = self._over(
            repair, lambda y: -np.expm1(-np.multiply.outer(y, rate)), marks
        )
        return busy * self.fails / rate, 1.0 - busy, busy / rate

    def _failed(self, s, life, marks) -> tuple:
        """The same from both up, with a ``life`` left to the first."""
        both = self.fails + self.mends

        def ends(x):
            x = x[:, None]
            down = -np.expm1(-both * x) * self.fails / both
            on = np.exp(-s * x)
            spent = -np.expm1(-s * x) / s
            return np.stack([on * down, on * (1.0 - down), spent], axis=1)

        down, up, spent = self._over(life, ends, marks)
        lost, back, busy = self._mended(s, self.repair, marks)
        spent = spent + life.never / s
        return down + up * lost, up * back, spent + up * busy

    def _started(self, s, marks) -> tuple:
        if self.mending:
            return self._mended(s, self.repair.aged(self.begun), marks)
        life = self.life.aged(self.begun) if self.begun else self.life
        return self._failed(s, life, marks)

    def chances(self, t: float, count: int = 64) -> np.ndarray:
        """The chances that both have been down by ``t`` and that they have
        not: their transforms summed back over so many terms (``count``),
        each to within 2e-8 of what it is at three times as long and, by its
        rounding, some 1e-12."""
        k, digits = np.arange(count), 18.0
        s = (digits + 2j * math.pi * k) / (2.0 * t)
        marks = t * np.linspace(0.0, 3.0, 13)
        ends, _, lasts = self._failed(s, self.life, marks)
        first, again, before = self._started(s, marks)
        new = np.array([ends / s, lasts]) / (ends + s * lasts)
        terms = np.real(np.array([first / s, before]) + again * new)
        terms[:, 0] /= 2.0
        # Euler's: a mean of the last partial sums.
        sums = np.cumsum(terms * (-1.0) ** k, axis=1)[:, -16:]
        shares = [math.comb(15, j) / 2.0**15 for j in range(16)]
        return math.exp(digits / 2.0) / t * (sums @ shares)

    def mean(self) -> float:
        """The mean time until both are first down."""
        if self.life.never:
            return math.inf
        s = np.array([1e-30 * self.fails])
        ends, _, lasts = self._failed(s, self.life, ())
        _, again, before = self._started(s, ())
        return float((before + again * lasts / ends)[0])

    def rbd(self) -> RepairableRBD:
        constant = surv.Exponential.from_params
        return RepairableRBD(
            [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")],
            {
                "a": {
                    "reliability": self.life.model(),
                    "repairability": self.repair.model(),
                },
                "b": {
                    "reliability": constant([self.fails]),
                    "repairability": constant([self.mends]),
                },
            },
        )

    def state(self) -> Dict[str, NodeState]:
        if self.mending:
            return {"a": NodeState(alive=False, down_for=self.begun)}
        return {"a": NodeState(age=self.begun)}


@drawn(
    "the transforms of the times between two instants at which all is as "
    "new, each an integral, summed back by Euler's method (J. Abate and W. "
    "Whitt, ORSA Journal on Computing 7(1), 1995, 36-43)"
)
def first_failure_beside_one_at_random(rng):
    """Two units, either of which is enough, one of any life and any repair
    (a share of which may take no time) and one that fails and is mended at
    random, from new, or with the first of an age or in a repair: how long
    until both are down."""
    share = "mean repair or task, as a share of the mean life"
    life = replace(unrepaired.a_life(rng), at_once=0.0)
    repair = a_repair(rng, life.mean * within(rng, share))
    fails = 1.0 / (life.mean * 10.0 ** rng.uniform(-1.0, 1.0))
    pair = BesideOneAtRandom(life, repair, fails, fails / within(rng, share))
    # (surpyval's mixtures have no such share.)
    one = isinstance(repair, unrepaired.Life) and repair.kind != "mixture"
    if one and rng.random() < 0.6:
        repair = replace(repair, at_once=float(rng.uniform(0.01, 0.6)))
        pair = replace(pair, repair=repair)
    if rng.random() < 0.3:
        pair = replace(pair, begun=life.mean * rng.uniform(0.0, 1.5))
    elif rng.random() < 0.3:
        long = repair.long if isinstance(repair, Fixed) else repair.mean
        pair = replace(pair, begun=long * rng.uniform(), mending=True)
    rbd, state = pair.rbd(), pair.state()
    longest = max(life.mean, 1.0 / fails)
    off, size = math.inf, np.ones(2)
    while np.any(off > 1e-4 * size):
        # (The sums tell too little just past the end of a guaranteed life or
        # of a fixed repair, where fewer of them give another answer.)
        (t,) = unrepaired.drawn_times(rng, longest, 1, 1e-3, 100.0)
        right = pair.chances(t)
        # (Nor where far more have failed at three times as long.)
        off = np.abs(pair.chances(t, 48) - right)
        off = off + 2e-8 * np.abs(pair.chances(3.0 * t))
        # They do not tell less than some 1e-12.
        size = np.maximum(right, 1e-8)

    def given():
        lasts = rbd.first_failure_sf(t, state=state)
        return [1.0 - lasts, lasts]

    yield Answer("RepairableRBD.first_failure_sf", given, right, size=size)
    yield Answer(
        "RepairableRBD.mean_time_to_first_failure",
        lambda: rbd.mean_time_to_first_failure(state=state),
        pair.mean(),
    )


@problem("closed form")
def first_failure_of_two_alike():
    """Two alike units that fail at random at a rate ``r`` each, either of
    which is enough, and repairs of any kind, each unit with a crew of its
    own. Both are up for ``1 / (2 r)`` on average, and then the other fails
    within the repair, or else both are up again: ``1 / r + 1 / (2 r (1 -
    E[exp(-r Y)]))`` until both are down, with repairs of a length ``Y``."""
    for r in (1e-3, 1e-6):
        for repair, lasts in (
            # E[exp(-r Y)] of a fixed repair, and of two Gamma ones.
            (surv.ExactEventTime.from_params([8.0]), math.exp(-8.0 * r)),
            (surv.Gamma.from_params([0.5, 0.05]), (1.0 + r / 0.05) ** -0.5),
            (surv.Gamma.from_params([30.5, 2.0]), (1.0 + r / 2.0) ** -30.5),
        ):
            unit = {
                "reliability": surv.Exponential.from_params([r]),
                "repairability": repair,
            }
            rbd = RepairableRBD(
                [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")],
                {"a": unit, "b": unit},
            )
            yield Answer(
                "RepairableRBD.mean_time_to_first_failure",
                rbd.mean_time_to_first_failure,
                1.0 / r + 1.0 / (2.0 * r * (1.0 - lasts)),
            )


@problem("closed form")
def first_failure_of_units_hardly_ever_repaired():
    """Units whose repairs take a thousand million of their lives: a pair
    has failed once both have, with the chance ``F_a F_b``; and a unit of a
    Gamma life of shape ``k`` and rate ``g``, beside one that fails at a
    rate ``r``, is outlived by it by ``(g / (g + r))^k / r`` on average."""
    r, constant = 2e-3, surv.Exponential.from_params
    t = np.array([1.0, 1000.0, 5000.0])
    for k, g in ((0.12, 1e-4), (0.5, 1e-3), (3.3, 0.01), (90.5, 0.2)):
        lives = {"a": surv.Gamma.from_params([k, g]), "b": constant([r])}
        rbd = RepairableRBD(
            [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")],
            {
                name: {"reliability": life, "repairability": constant([1e-12])}
                for name, life in lives.items()
            },
        )
        yield Answer(
            "RepairableRBD.first_failure_sf failed",
            lambda rbd=rbd: 1.0 - rbd.first_failure_sf(t),
            special.gammainc(k, g * t) * -np.expm1(-r * t),
        )
        yield Answer(
            "RepairableRBD.mean_time_to_first_failure",
            rbd.mean_time_to_first_failure,
            k / g + (g / (g + r)) ** k / r,
        )
