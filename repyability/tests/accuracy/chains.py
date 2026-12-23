"""Systems given by their states and the rates between them, against the
matrix exponential in 150 digits, closed forms and published examples."""

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Tuple

import mpmath
import numpy as np

from repyability import MarkovModel
from repyability.tests.accuracy.standard import Answer, drawn, problem

HOW = "the matrix exponential, and linear equations solved, in 150 digits"
SAID = "MarkovModel."

#: Digits enough for a time of ``FOR_EVER``, by which any chain here has
#: settled, to be doubled up to with a hundred left.
DIGITS, FOR_EVER = 150, mpmath.mpf(10) ** 40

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

    def slope(value) -> float:
        above, below = map(value, either)
        return float((above - below) / (2 * step) * rate)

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
                slope(lambda s: value(s, spent_by(s))),
            )
    if sure_to_fail(system):
        yield Answer(
            SAID + "parameter_sensitivity",
            lambda: rate
            * model.parameter_sensitivity(of="mean_time_to_first_failure")[
                move
            ]["rate"],
            slope(lambda s: sum(s.before_failure())),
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
