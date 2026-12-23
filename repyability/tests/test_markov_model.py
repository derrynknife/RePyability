"""A whole system given as one Markov model (UC-180): against closed forms
worked by hand, published examples, and the diagram that is the same
system."""

import inspect
import json
import math
from fractions import Fraction

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    ExpectedVisits,
    MarkovComponent,
    MarkovCost,
    MarkovModel,
    RepairableRBD,
)
from repyability.rbd import routes
from repyability.tests.catalogue import markov_model_kinds
from repyability.tests.test_analysis_routes import behaves_as_reported

# Two identical elements, either of which is enough, each with a repair team
# (IEC 61165's one-out-of-two system with two restoration teams).
LAM, MU = 1 / 2000, 1 / 200


def pair(**options):
    given = {"up": ["both", "one"], **options}
    if "capacity" in options:
        del given["up"]
    return MarkovModel(
        ["both", "one", "none"],
        {
            ("both", "one"): 2 * LAM,
            ("one", "both"): MU,
            ("one", "none"): LAM,
            ("none", "one"): 2 * MU,
        },
        **given,
    )


def close(right, rel=1e-12):
    return pytest.approx(right, rel=rel, abs=0.0)


# -- the pair, by hand ------


def test_the_pair_in_the_long_run():
    # Each element is down for q = lam / (lam + mu) of the time, on its own.
    q = LAM / (LAM + MU)
    model = pair()
    assert model.steady_state() == {
        "both": close((1 - q) ** 2),
        "one": close(2 * q * (1 - q)),
        "none": close(q**2),
    }
    assert model.mean_unavailability() == close(q**2)
    assert model.mean_availability() == close(1 - q**2)
    frequency = 2 * q * (1 - q) * LAM
    assert model.system_failure_frequency() == close(frequency)
    assert model.mean_time_between_failures() == close(1 / frequency)
    assert model.mean_up_time() == close((1 - q**2) / frequency)
    assert model.mean_down_time() == close(1 / (2 * MU))
    assert model.vesely_rate() == close(frequency / (1 - q**2))
    assert model.mean_time_to_first_failure() == close(
        (3 * LAM + MU) / (2 * LAM**2)
    )


T = np.array([0.0, 0.01, 1.0, 40.0, 1e3, 1e5, 1e9])


def test_the_pair_over_time():
    # From new each element is down with q(t) = q (1 - exp(-s t)), s = lam +
    # mu, on its own.
    s = LAM + MU
    q = -LAM / s * np.expm1(-s * T)
    model = pair()
    np.testing.assert_allclose(model.point_unavailability(T), q**2, rtol=1e-11)
    np.testing.assert_allclose(
        model.point_availability(T), 1 - q**2, rtol=1e-12
    )
    np.testing.assert_allclose(
        model.failure_frequency(T), 2 * LAM * q * (1 - q), rtol=1e-11
    )
    np.testing.assert_allclose(
        model.vesely_rate(T), 2 * LAM * q * (1 - q) / (1 - q**2), rtol=1e-11
    )
    probabilities = model.state_probabilities(T)
    np.testing.assert_allclose(probabilities["one"], 2 * q * (1 - q))


def test_the_pair_s_first_failure():
    # Its survival function is a mixture of two exponentials, whose rates
    # are the roots of x^2 - (3 lam + mu) x + 2 lam^2; its small chances, to
    # their own digits, by the series 1 - R = lam^2 t^2 - ...
    model = pair()
    total = 3 * LAM + MU
    root = math.sqrt(total**2 - 8 * LAM**2)
    fast, slow = (total + root) / 2, (total - root) / 2
    for t in (40.0, 1e3, 2e4, 1e5):
        right = (
            fast * math.exp(-slow * t) - slow * math.exp(-fast * t)
        ) / root
        assert model.first_failure_sf(t) == close(right, 1e-11)
        assert model.first_failure_ff(t) == pytest.approx(
            1 - right, rel=1e-9, abs=1e-15
        )
    t = 1e-6
    assert model.first_failure_ff(t) == close((LAM * t) ** 2, 1e-7)


def test_the_two_generators_as_published():
    # ReliaSoft, "Markov Diagrams", System Analysis Reference (help.
    # reliasoft.com, 2025): over 20,000 h the system is 82.8% of the time
    # fully operational, 16.4% at half its output and 0.8% down; with no way
    # back from its failure, it is by then failed with 78.7%, at half with
    # 3.3% and full with 18.0%.
    shares = pair().expected_visits(20000.0).time
    assert [round(100 * time / 20000.0, 1) for time in shares.values()] == [
        82.8,
        16.4,
        0.8,
    ]
    ends = MarkovModel(
        ["both", "one", "none"],
        {
            ("both", "one"): 2 * LAM,
            ("one", "both"): MU,
            ("one", "none"): LAM,
        },
        up=["both", "one"],
    )
    chances = ends.state_probabilities(20000.0)
    assert [round(100 * p, 1) for p in chances.values()] == [18.0, 3.3, 78.7]
    assert chances["none"] == close(pair().first_failure_ff(20000.0))
    # The article's single unit, by its formula.
    unit = MarkovModel(
        ["working", "failed"],
        {("working", "failed"): 0.0001, ("failed", "working"): 0.01},
        up=["working"],
    )
    assert unit.point_availability(500.0) == close(
        0.01 / 0.0101 + 0.0001 / 0.0101 * math.exp(-0.0101 * 500.0)
    )


def test_a_triad_with_imperfect_recovery_as_published():
    # R. W. Butler and S. C. Johnson, "Techniques for Modeling the
    # Reliability of Fault-Tolerant Systems With the Markov State-Space
    # Approach", NASA RP-1348 (1995), Figure 23 and the table on page 28: a
    # triad that recovers from its first fault with probability C, over a
    # flight of 10 h at 1e-4 faults an hour in each. The program's bounds.
    lam, flight = 1e-4, 10.0
    published = {
        0.9: (3.02245e-04, 3.02700e-04),
        0.95: (1.52620e-04, 1.52850e-04),
        0.99: (3.29200e-05, 3.29700e-05),
        1.0: (2.99500e-06, 3.00000e-06),
    }
    for covered, (low, high) in published.items():
        rates = {
            ("three", "two"): 3 * covered * lam,
            ("two", "exhausted"): 2 * lam,
        }
        if covered < 1:
            rates[("three", "uncovered")] = 3 * (1 - covered) * lam
        states = ["three", "two", "exhausted", "uncovered"]
        triad = MarkovModel(
            states if covered < 1 else states[:3], rates, up=["three", "two"]
        )
        failed = triad.first_failure_ff(flight)
        # By hand: 1 - exp(-3 a) - 3 C (exp(-2 a) - exp(-3 a)), a = 0.001.
        a = lam * flight
        uncovered = -(1 - covered) * math.expm1(-3 * a)
        exhausted = covered * (1 + 2 * math.exp(-3 * a) - 3 * math.exp(-2 * a))
        assert failed == pytest.approx(uncovered + exhausted, rel=1e-9)
        assert low * (1 - 1e-6) <= failed <= high * (1 + 1e-6)
        if covered < 1:
            assert triad.state_probabilities(flight)["uncovered"] == close(
                uncovered
            )


def test_a_tiny_chance_keeps_its_digits():
    # Five computers, two failures from the end: C(5, 4) terms of 1e-5 an
    # hour each, over a minute. The chance is 1 - (1 - q)^5 ... by hand, a
    # binomial of q = 1 - exp(-lam t), its least terms summed first.
    lam, t = 1e-5, 1 / 60
    n = 5
    states = list(range(n + 1))
    model = MarkovModel(
        states,
        {(k, k + 1): (n - k) * lam for k in range(n)},
        up=[0, 1, 2],
    )
    q = Fraction(-math.expm1(-lam * t))
    right = sum(
        math.comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(3, n + 1)
    )
    assert model.first_failure_ff(t) == close(float(right), 1e-10)
    assert float(right) < 1e-19


# -- time in each state, and costs ------


def machine(**options):
    return MarkovModel(
        ["runs", "broken"],
        {("runs", "broken"): 0.01, ("broken", "runs"): 0.25},
        up=["runs"],
        **options,
    )


def time_broken(t):
    """The expected time the machine is broken by ``t``."""
    s = 0.26
    return 0.01 / s * (t + np.expm1(-s * t) / s)


def test_the_expected_time_in_each_state_and_the_visits_to_it():
    model = machine()
    t = np.array([0.0, 2.0, 1000.0])
    out = model.expected_visits(t)
    assert isinstance(out, ExpectedVisits)
    down = time_broken(t)
    np.testing.assert_allclose(out.time["broken"], down, rtol=1e-12)
    np.testing.assert_allclose(out.time["runs"], t - down, rtol=1e-12)
    np.testing.assert_allclose(out.visits["broken"], 0.01 * (t - down))
    np.testing.assert_allclose(out.visits["runs"], 0.25 * down)
    np.testing.assert_allclose(out.moves[("broken", "runs")], 0.25 * down)
    np.testing.assert_array_equal(out.window, t)
    np.testing.assert_allclose(
        model.expected_failures(t), out.visits["broken"]
    )
    # A state entered from two others is entered as often as both moves.
    years = pair().expected_visits(20000.0)
    into = years.moves["both", "one"] + years.moves["none", "one"]
    assert years.visits["one"] == close(into)
    assert years.moves["none", "one"] == close(2 * MU * years.time["none"])
    # Over a window the shares; at one of no length, the start.
    np.testing.assert_allclose(
        model.mission_unavailability(t), [0.0, *(down[1:] / t[1:])]
    )
    assert model.mission_availability(0.0) == 1.0
    one = model.expected_visits(2.0)
    assert isinstance(one.time["broken"], float)
    json.dumps(one.to_dict())


def test_the_costs_of_a_window_and_their_present_value():
    model = machine(
        cost_rates={"broken": 200.0, "runs": -3.0},
        move_costs={("runs", "broken"): 500.0},
    )
    t = np.array([0.0, 2.0, 1000.0])
    out = model.expected_cost(t)
    assert isinstance(out, MarkovCost)
    down = time_broken(t)
    parts = 200.0 * down, -3.0 * (t - down), 500.0 * 0.01 * (t - down)
    np.testing.assert_allclose(out.by_state["broken"], parts[0], rtol=1e-12)
    np.testing.assert_allclose(out.by_state["runs"], parts[1], rtol=1e-12)
    np.testing.assert_allclose(out.by_move[("runs", "broken")], parts[2])
    np.testing.assert_allclose(out.mean, sum(parts), rtol=1e-12)
    long_run = 0.01 / 0.26 * 200.0 + 0.25 / 0.26 * (0.01 * 500.0 - 3.0)
    assert model.expected_cost_rate() == close(long_run)
    assert model.expected_cost(1e12).cost_rate == close(long_run, 1e-9)
    # Discounted at r: each cost at s for exp(-r s), by its integral.
    r, s = 1e-3, 0.26
    q = 0.01 / s

    def present(t):
        """The integral of exp(-r u) q (1 - exp(-s u)) to t."""
        return q * (-np.expm1(-r * t) / r + np.expm1(-(r + s) * t) / (r + s))

    def worth(t):
        whole = -np.expm1(-r * t) / r
        return 200.0 * present(t) + 2.0 * (whole - present(t))

    for t in (2.0, 1000.0, math.inf):
        got = model.expected_cost(t, discount_rate=r)
        assert got.mean == pytest.approx(worth(t), rel=1e-11)
        assert got.discount_rate == r
    several = model.expected_cost([2.0, math.inf], discount_rate=r)
    np.testing.assert_allclose(several.mean, [worth(2.0), worth(math.inf)])


def test_a_rate_that_discounts_everything_away_is_warned_of():
    model = machine(cost_rates={"broken": 200.0})
    with pytest.warns(UserWarning, match="longest mean stay in a state"):
        model.expected_cost(math.inf, discount_rate=0.5)


# -- where a chain ends ------


def test_a_chain_that_ends_in_one_of_two_ways():
    # Tripped safely at 1e-4 or lost at 1e-7, whichever comes first.
    model = markov_model_kinds()["ends safe or not"]
    lost = 0.9 * 1e-7 / (1e-4 + 1e-7)
    assert model.steady_state() == {
        "running": 0.0,
        "tripped": close(1 - lost),
        "accident": close(lost),
    }
    assert model.mean_unavailability() == close(lost)
    assert model.system_failure_frequency() == 0.0
    assert model.mean_time_to_first_failure() == math.inf
    # Its first failure: 1e-7 an hour while it runs.
    t = 5000.0
    assert model.first_failure_ff(t) == close(
        -lost * math.expm1(-(1e-4 + 1e-7) * t)
    )
    for method in ("mean_up_time", "mean_down_time"):
        with pytest.raises(routes.Refused, match="'tripped'; 'accident'"):
            getattr(model, method)()
    # The chance of ending there moves with the rates as the ratio does.
    moved = model.parameter_sensitivity()
    total = 1e-4 + 1e-7
    assert moved[("running", "accident")]["rate"] == close(
        -0.9 * 1e-4 / total**2
    )
    assert moved[("running", "tripped")]["rate"] == close(
        0.9 * 1e-7 / total**2
    )
    # Started where it ends, it stays.
    after = MarkovModel(
        model.states, model.rates, up=model.up, start="accident"
    )
    assert after.mean_up_time() == 0.0
    assert after.mean_down_time() == math.inf
    assert after.mean_time_between_failures() == math.inf
    assert math.isnan(after.vesely_rate())
    assert after.mean_time_to_first_failure() == 0.0
    assert after.first_failure_ff(1.0) == 1.0


def test_a_system_that_is_up_in_every_state():
    model = markov_model_kinds()["always up"]
    assert model.mean_availability() == 1.0
    assert model.mean_unavailability() == 0.0
    assert model.mean_up_time() == math.inf
    assert model.mean_down_time() == 0.0
    assert model.mean_time_to_first_failure() == math.inf
    assert model.first_failure_ff(1e6) == 0.0
    assert model.capacity_distribution().mean == close((2 * 0.1 + 0.01) / 0.11)


def test_a_start_that_is_not_known():
    # Half the time found broken: failed at 0 with that chance.
    model = MarkovModel(
        ["runs", "broken"],
        {("runs", "broken"): 0.01, ("broken", "runs"): 0.25},
        up=["runs"],
        start={"runs": 0.5, "broken": 0.5},
    )
    assert model.first_failure_sf(100.0) == close(0.5 * math.exp(-1.0))
    assert model.mean_time_to_first_failure() == close(50.0)
    assert model.point_availability(0.0) == 0.5


# -- capacity ------


def test_what_it_delivers():
    model = pair(capacity={"both": 1000, "one": 500, "none": 0})
    q = LAM / (LAM + MU)
    out = model.capacity_distribution()
    assert out.levels.tolist() == [0.0, 500.0, 1000.0]
    np.testing.assert_allclose(
        out.probabilities, [q**2, 2 * q * (1 - q), (1 - q) ** 2]
    )
    assert out.mean == close(1000 * (1 - q))
    at = model.point_capacity([0.0, 100.0])
    down = -q * math.expm1(-(LAM + MU) * 100.0)
    np.testing.assert_allclose(
        at.probabilities[:, 1],
        [down**2, 2 * down * (1 - down), (1 - down) ** 2],
    )
    over = model.mission_capacity(20000.0)
    np.testing.assert_allclose(
        over.probabilities[::-1],
        [t / 20000.0 for t in model.expected_visits(20000.0).time.values()],
    )


# -- its rates as levers ------


def test_the_derivatives_of_the_long_run():
    # A chain in a line: the shares are 1, a and a b over their sum, a =
    # r01 / r10 and b = r12 / r21.
    model = pair(
        cost_rates={"none": 2000.0, "both": 7.0},
        move_costs={("both", "one"): 1500.0, ("one", "none"): 900.0},
    )
    rates = [Fraction(value) for value in model.rates.values()]

    def values(rates):
        out, back, fail, mend = rates
        weights = [1, out / back, out / back * fail / mend]
        shares = [w / sum(weights) for w in weights]
        frequency = shares[1] * fail
        cost = (
            2000 * shares[2]
            + 7 * shares[0]
            + 1500 * shares[0] * out
            + 900 * frequency
        )
        # The mean time from both up until none is: from the equations
        # m0 = 1 / out + m1, m1 = 1 / (back + fail) + back m0 / (back + fail)
        first = (out + back + fail) / (out * fail)
        return -shares[2], frequency, cost, first

    of = (
        "availability",
        "failure_frequency",
        "cost_rate",
        "mean_time_to_first_failure",
    )
    moved = model.parameter_sensitivity(of=of)
    for i, move in enumerate(model.rates):
        # A central difference of a step so small, in exact arithmetic, that
        # its error is past the last digit.
        step = rates[i] / 10**10
        high, low = list(rates), list(rates)
        high[i] += step
        low[i] -= step
        for quantity, up, down in zip(of, values(high), values(low)):
            right = float((up - down) / (2 * step))
            assert moved[quantity][move]["rate"] == pytest.approx(
                right, rel=1e-9, abs=1e-12
            )


def test_the_derivatives_over_time():
    # One unit's unavailability is lam / s (1 - exp(-s t)), s = lam + mu.
    lam, mu, t = 0.01, 0.25, 6.0
    model = machine(move_costs={("broken", "runs"): 40.0})
    s, gone = lam + mu, math.exp(-0.26 * 6.0)
    by_sum = -lam / s**2 * (1 - gone) + lam / s * t * gone
    moved = model.parameter_sensitivity(x=t)
    assert moved[("runs", "broken")]["rate"] == close(
        -(1 - gone) / s - by_sum, 1e-11
    )
    assert moved[("broken", "runs")]["rate"] == close(-by_sum, 1e-11)
    both = model.parameter_sensitivity(x=[0.0, t])
    assert both[("broken", "runs")]["rate"].tolist() == [
        0.0,
        moved[("broken", "runs")]["rate"],
    ]

    # Over a window, against the closed form's own differences.
    def mean_down(lam, mu):
        s = lam + mu
        return lam / s * (1 + math.expm1(-s * t) / (s * t))

    over = model.parameter_sensitivity(
        window=t, of=("availability", "cost_rate", "failure_frequency")
    )
    h = 1e-5
    slopes = {
        ("runs", "broken"): (mean_down(lam + h, mu) - mean_down(lam - h, mu)),
        ("broken", "runs"): (mean_down(lam, mu + h) - mean_down(lam, mu - h)),
    }
    for move, change in slopes.items():
        slope = change / (2 * h)
        assert over["availability"][move]["rate"] == pytest.approx(
            -slope, rel=1e-6
        )
        # Each repair costs 40, at mu while it is broken; and it fails at
        # lam while it runs.
        repaired = 40.0 * (
            mu * slope + (mean_down(lam, mu) if move[0] == "broken" else 0.0)
        )
        assert over["cost_rate"][move]["rate"] == pytest.approx(
            repaired, rel=1e-6
        )
        failing = -lam * slope + (
            1 - mean_down(lam, mu) if move[0] == "runs" else 0.0
        )
        assert over["failure_frequency"][move]["rate"] == pytest.approx(
            failing, rel=1e-6
        )


def test_its_rates_are_its_levers():
    model = pair(cost_rates={"none": 2000.0})
    levers = model.levers()
    assert [lever.key for lever in levers] == list(model.rates)
    assert {lever.name for lever in levers} == {"rate"}
    assert levers[0].value == 2 * LAM
    assert levers[0].bounds == (0.0, math.inf)
    faster = model.with_levers({(("one", "both"), "rate"): 1 / 50})
    assert faster.rates[("one", "both")] == 1 / 50
    assert faster.cost_rates == {"none": 2000.0}
    assert model.rates[("one", "both")] == MU
    assert (
        faster.steady_state()
        == model.with_rates({("one", "both"): 1 / 50}).steady_state()
    )
    with pytest.raises(ValueError, match="no transition"):
        model.with_levers({("both", "rate"): 1.0})
    with pytest.raises(ValueError, match="positive and finite"):
        model.with_levers({(("one", "both"), "rate"): 0.0})
    # The tornado is the model rebuilt at each end.
    rows = {row.key: row for row in model.tornado(quantity="cost_rate").rows}
    slower = model.with_rates({("one", "both"): 0.9 * MU})
    assert rows[("one", "both")].value_low == close(
        slower.expected_cost_rate()
    )
    first = model.tornado(quantity="mean_time_to_first_failure")
    assert first.base_value == close(13000.0)
    assert {row.key: row.swing for row in first.rows}[("none", "one")] == 0.0
    at = model.tornado(x=100.0, ranges={(("one", "none"), "rate"): (0.1, 1)})
    assert at.rows[0].key == ("one", "none")


# -- against the diagram that is the same system ------


def test_a_diagram_s_states_written_out():
    # A pump in series with a pair of valves, each repaired on its own: the
    # eight states written out, and the diagram.
    lives = {"a": (0.002, 0.05), "b": (0.003, 0.1), "pump": (0.0005, 0.2)}
    names = list(lives)
    states = [
        tuple(bool(i >> k & 1) for k in range(3)) for i in range(7, -1, -1)
    ]
    rates = {}
    for state in states:
        for k, name in enumerate(names):
            other = tuple(
                not up if j == k else up for j, up in enumerate(state)
            )
            rates[(state, other)] = lives[name][0 if state[k] else 1]
    model = MarkovModel(
        states, rates, up=[s for s in states if s[2] and (s[0] or s[1])]
    )
    E = surv.Exponential.from_params
    diagram = RepairableRBD(
        [
            ("s", "a"),
            ("s", "b"),
            ("a", "pump"),
            ("b", "pump"),
            ("pump", "t"),
        ],
        {
            name: {"reliability": E([lam]), "repairability": E([mu])}
            for name, (lam, mu) in lives.items()
        },
        downtime_cost_rate=100.0,
    )
    for method in (
        "mean_unavailability",
        "system_failure_frequency",
        "mean_up_time",
        "mean_down_time",
        "mean_time_to_first_failure",
    ):
        assert getattr(model, method)() == pytest.approx(
            getattr(diagram, method)(), rel=1e-9
        )
    t = np.array([1.0, 20.0, 500.0])
    for method in (
        "point_unavailability",
        "mission_unavailability",
        "failure_frequency",
        "vesely_rate",
        "expected_failures",
        "first_failure_sf",
    ):
        np.testing.assert_allclose(
            getattr(model, method)(t), getattr(diagram, method)(t), rtol=1e-8
        )
    again = MarkovModel.from_json(model.to_json())
    assert again.states == model.states
    assert again.rates == model.rates


# -- what it is given ------


def test_what_it_is_given_is_checked():
    rates = {("a", "b"): 1.0, ("b", "a"): 2.0}
    with pytest.raises(ValueError, match="'c'.*never reached.*start="):
        MarkovModel(["a", "b", "c"], rates, up=["a"])
    # Said to be so, it may never be in one.
    apart = MarkovModel(["a", "b", "c"], rates, up=["a"], start="a")
    assert apart.steady_state()["c"] == 0.0
    with pytest.raises(ValueError, match="up in none"):
        MarkovModel(["a", "b"], rates, up=[])
    with pytest.raises(ValueError, match="up in none"):
        MarkovModel(["a", "b"], rates, capacity={"a": 0, "b": 0})
    with pytest.raises(ValueError, match="names the state 'x'"):
        MarkovModel(["a", "b"], rates, up=["a"], cost_rates={"x": 1.0})
    with pytest.raises(TypeError, match="must be a number"):
        MarkovModel(["a", "b"], rates, up=["a"], cost_rates={"a": "1"})
    with pytest.raises(ValueError, match="must be finite"):
        MarkovModel(["a", "b"], rates, up=["a"], cost_rates={"a": math.inf})
    with pytest.raises(TypeError, match="cost_rates must be a dict"):
        MarkovModel(["a", "b"], rates, up=["a"], cost_rates=5.0)
    with pytest.raises(ValueError, match="has no rate"):
        MarkovModel(
            ["a", "b"], {("a", "b"): 1.0}, up=["a"], move_costs={("b", "a"): 1}
        )
    chain = range(502)
    with pytest.raises(NotImplementedError, match="at most 500 states"):
        MarkovModel(chain, {(i, i + 1): 1.0 for i in range(501)}, up=[0])


def test_what_it_is_asked_is_checked():
    model = pair()
    with pytest.raises(ValueError, match="finite and non-negative"):
        model.point_availability(-1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        model.expected_visits(math.inf)
    with pytest.raises(routes.Refused, match="no costs.*cost_rates"):
        model.expected_cost(10.0)
    with pytest.raises(routes.Refused, match="no costs"):
        model.parameter_sensitivity(of="cost_rate")
    with pytest.raises(routes.Refused, match="no capacities.*capacity="):
        model.capacity_distribution()
    with pytest.raises(ValueError, match="of must be"):
        model.parameter_sensitivity(of="reliability")
    with pytest.raises(ValueError, match="not both"):
        model.parameter_sensitivity(x=1.0, window=2.0)
    with pytest.raises(ValueError, match="leave out x and window"):
        model.parameter_sensitivity(x=1.0, of="mean_time_to_first_failure")
    with pytest.raises(ValueError, match="one time"):
        model.tornado(x=[1.0, 2.0])
    with pytest.raises(routes.Refused, match="may never fail"):
        markov_model_kinds()["always up"].parameter_sensitivity(
            of="mean_time_to_first_failure"
        )
    priced = pair(cost_rates={"none": 1.0})
    with pytest.raises(ValueError, match="finite without a discount_rate"):
        priced.expected_cost(math.inf)


def test_it_is_saved_and_read_back():
    for name, model in markov_model_kinds().items():
        again = MarkovModel.from_json(model.to_json())
        assert again.to_dict() == model.to_dict(), name
        assert again.steady_state() == model.steady_state()
    with pytest.raises(ValueError, match="Not a Markov model"):
        MarkovModel.from_dict(
            MarkovComponent([0, 1], {(0, 1): 1}, [0]).to_dict()
        )


# -- its routes ------

X = np.array([1.0, 50.0])

#: How the checks call each method of a Markov model that
#: ``analysis_routes()`` reports.
MARKOV_CALLS = {
    **{
        name: (lambda name: lambda model: getattr(model, name)())(name)
        for name in (
            "steady_state",
            "mean_availability",
            "mean_unavailability",
            "system_failure_frequency",
            "vesely_rate",
            "mean_time_between_failures",
            "mean_up_time",
            "mean_down_time",
            "mean_time_to_first_failure",
            "capacity_distribution",
            "expected_cost_rate",
            "parameter_sensitivity",
            "tornado",
        )
    },
    **{
        name: (lambda name: lambda model: getattr(model, name)(X))(name)
        for name in (
            "state_probabilities",
            "expected_visits",
            "point_availability",
            "point_unavailability",
            "mission_availability",
            "mission_unavailability",
            "failure_frequency",
            "expected_failures",
            "first_failure_sf",
            "first_failure_ff",
            "point_capacity",
            "mission_capacity",
            "expected_cost",
        )
    },
}


@pytest.mark.parametrize("name", sorted(markov_model_kinds()))
def test_every_method_does_what_the_report_says(name):
    model = markov_model_kinds()[name]
    report = model.analysis_routes()
    assert set(report) == set(MARKOV_CALLS)
    for method, call in MARKOV_CALLS.items():
        behaves_as_reported(report[method], lambda: call(model))
        assert report[method].route in (routes.EXACT, routes.REFUSED)


def test_the_report_covers_every_public_analysis():
    not_analyses = {
        "analysis_routes",
        "from_dict",
        "from_json",
        "to_dict",
        "to_json",
        "levers",
        "with_levers",
        "with_rates",
    }
    public = {
        name
        for name, _ in inspect.getmembers(MarkovModel, callable)
        if not name.startswith("_")
    }
    assert set(MARKOV_CALLS) == public - not_analyses


def redundant(n, spare, lam, mu, name=lambda k: k, order=None, back=True):
    """``n`` machines repaired each on its own, down with one more than
    ``spare`` failed: its states the number failed, each called ``name``."""
    size = n if back else spare + 1
    rates = {(name(k), name(k + 1)): (n - k) * lam for k in range(size)}
    rates |= {
        (name(k + 1), name(k)): (k + 1) * mu
        for k in range(size if back else spare)
    }
    states = [name(k) for k in order or range(size + 1)]
    up = [name(k) for k in range(spare + 1)]
    return MarkovModel(states, rates, up=up, start=name(0))


@pytest.mark.parametrize(
    "name, order",
    [
        (lambda k: k, None),  # by the number failed: the likeliest first
        (lambda k: 200 - k, None),  # by the number up, but in that order
        (lambda k: k, range(200, -1, -1)),  # the least likely first
        (lambda k: k, [200, *range(200)]),  # the last failed state first
    ],
)
def test_states_listed_in_any_order(name, order):
    # Two hundred machines, each down a thousandth of the time: the last
    # states are likely with 1e-600, which no number holds.
    lam, mu = 1e-4, 0.1
    model = redundant(200, 100, lam, mu, name, order)
    q = Fraction(lam) / (Fraction(lam) + Fraction(mu))
    steady = model.steady_state()
    for k in (0, 1, 5, 40, 90, 100):
        right = math.comb(200, k) * q**k * (1 - q) ** (200 - k)
        assert steady[name(k)] == close(float(right), 1e-12)
    assert steady[name(200)] == 0.0


def test_a_time_past_any_number():
    # Half of four hundred machines spare: the mean time to the first
    # failure is past 1e400, and with no way back from it there is no long
    # run to be had, only values over time.
    spare = redundant(400, 200, 1e-4, 0.1)
    assert spare.mean_time_to_first_failure() == math.inf
    ends = redundant(400, 200, 1e-4, 0.1, back=False)
    assert ends.point_availability(1e6) == 1.0
    assert ends.mean_time_to_first_failure() == math.inf
    report = ends.analysis_routes()
    assert report["point_availability"].route == routes.EXACT
    for method in ("steady_state", "mean_up_time", "parameter_sensitivity"):
        with pytest.raises(NotImplementedError, match="past 1e308") as error:
            getattr(ends, method)()
        assert report[method] == routes.refused(str(error.value))


def test_a_large_model_s_first_failure():
    # Sixty of a hundred machines needed, each with its own repair, against
    # the mean time to first passage of a chain that moves a step at a time:
    # from k failed to k + 1, the shares up to k over k's own share and rate.
    n, spare, lam, mu = 100, 40, 1e-3, 1e-1
    total, weights = Fraction(0), [Fraction(1)]
    for k in range(spare + 1):
        fails = (n - k) * Fraction(lam)
        total += sum(weights) / (weights[k] * fails)
        weights.append(weights[k] * fails / ((k + 1) * Fraction(mu)))
    model = redundant(n, spare, lam, mu)
    assert model.mean_time_to_first_failure() == close(float(total), 1e-10)
