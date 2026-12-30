"""Units that run one after another, worked out as tables of when each is
called on (``InTurnSurvival``), and the nodes that rest on them: a
``StandbyModel`` with one unit operating, a ``RepeatedStandbyNode`` and a
``DegradingNode``.

The right values are closed forms (gammas of one rate add up to a gamma,
exponentials to a hypoexponential, uniforms to a trapezium) and integrals
worked out here by quadrature; both the chance of failing and the chance
of working are checked relative to themselves, from the first instants to
the far tail."""

import itertools

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import betainc, exprel
from scipy.stats import norm
from surpyval import (
    ExactEventTime,
    Exponential,
    FixedEventProbability,
    Gamma,
    LogNormal,
    Uniform,
    Weibull,
)

from repyability.rbd import _tabulated
from repyability.rbd._dependent_lifetimes import InTurnSurvival
from repyability.rbd._tabulated import over, tabulated_life
from repyability.rbd.degrading_node import DegradingNode
from repyability.rbd.repeated_standby_node import RepeatedStandbyNode
from repyability.rbd.standby_node import StandbyModel

E, G = Exponential.from_params, Gamma.from_params
LN, U, W = LogNormal.from_params, Uniform.from_params, Weibull.from_params
#: No table may say that it did not settle, but where a test expects it.
pytestmark = pytest.mark.filterwarnings("error:A life made of several")
#: The chances at which a life is read on either side.
TAILS = 10.0 ** np.arange(-12.0, 0.0)


def agree(life, right, rtol=1e-5):
    """A life's chances of failing and of working are those of the model
    ``right``, each relative to itself, down to 1e-12 on either side."""
    t = np.concatenate((right.qf(TAILS), right.isf(TAILS)))
    np.testing.assert_allclose(life.ff(t), right.ff(t), rtol=rtol)
    np.testing.assert_allclose(life.sf(t), right.sf(t), rtol=rtol)


@pytest.mark.parametrize(
    "shapes",
    [
        (0.5, 0.5),
        (1 / 3, 1 / 3, 1 / 3),
        (1.0, 1.0, 1.0),
        (0.2, 40.0),
        (0.11, 7.0, 2.5, 1.0, 0.3),
        (25.0, 60.0, 4.0),
    ],
)
def test_gammas_of_one_rate_add_up_to_a_gamma(shapes):
    # A density rising as a small power of the time from 0 is followed as
    # closely as any other.
    life = InTurnSurvival([G([shape, 0.01]) for shape in shapes])
    agree(life, G([sum(shapes), 0.01]))
    assert life.mean() == pytest.approx(sum(shapes) / 0.01, rel=1e-6)
    # Each unit's end is the sum's so far.
    for j, call in enumerate(life.calls, 1):
        agree(_Table(call), G([sum(shapes[:j]), 0.01]))


class _Table:
    """A table read as a life is."""

    def __init__(self, table):
        self.ff, self.sf = table.by, table.later


def test_exponentials_of_different_rates_are_a_hypoexponential():
    life = InTurnSurvival([E([1.0]), E([2.0])])
    t = np.array([1e-6, 1e-3, 0.5, 1.0, 2.0, 4.0, 8.0, 25.0])
    np.testing.assert_allclose(
        life.sf(t), 2.0 * np.exp(-t) - np.exp(-2.0 * t), rtol=1e-5
    )
    # (1 - exp(-t)) ** 2, to its own digits.
    np.testing.assert_allclose(life.ff(t), np.expm1(-t) ** 2, rtol=1e-5)
    # The first is over and the second runs: exp(-t) - exp(-2 t).
    np.testing.assert_allclose(
        life.running(1, t), np.exp(-t) - np.exp(-2.0 * t), rtol=1e-5
    )
    np.testing.assert_allclose(life.running(0, t), np.exp(-t), rtol=1e-12)


def test_a_time_far_shorter_than_the_other():
    a, b = 0.5, 5e5
    life = InTurnSurvival([E([a]), E([b])])
    t = np.array([1e-9, 1e-6, 1e-3, 1.0, 40.0])
    np.testing.assert_allclose(
        life.sf(t), (b * np.exp(-a * t) - a * np.exp(-b * t)) / (b - a), 1e-5
    )
    # The integral of a exp(-a u) (1 - exp(-b (t - u))), its digits kept.
    ff = [
        quad(
            lambda u: -a * np.exp(-a * u) * np.expm1(-b * (x - u)),
            max(0.0, x - 60.0 / b),
            x,
            epsabs=0.0,
            epsrel=1e-10,
            limit=500,
        )[0]
        - np.expm1(-a * max(0.0, x - 60.0 / b))
        for x in t
    ]
    np.testing.assert_allclose(life.ff(t), ff, rtol=1e-5)


def _pair_of_lognormals(spread, t):
    """The chances that two LogNormal(ln 1000, spread) in turn are over by
    ``t``, and that they are not: integrals over the shorter part ``u`` of
    ``t``, before the first's end or after it, by a Gauss-Legendre rule on
    even cells of its log."""

    def scaled(x):
        return (np.log(x) - np.log(1000.0)) / spread

    ends = np.linspace(np.log(t / 2.0) - 60.0, np.log(t / 2.0), 401)
    points, weights = np.polynomial.legendre.leggauss(12)
    half = np.diff(ends)[:, None] / 2.0
    u = np.exp(ends[:-1, None] + half * (1.0 + points))
    first = norm.pdf(scaled(u)) / spread * half * weights
    last = u / (t - u) * norm.pdf(scaled(t - u)) / spread * half * weights
    failed = first * norm.cdf(scaled(t - u)) + last * norm.cdf(scaled(u))
    works = first * norm.sf(scaled(t - u)) + last * norm.sf(scaled(u))
    return failed.sum(), norm.sf(scaled(t)) + works.sum()


@pytest.mark.parametrize("spread", [0.1, 1.5, 3.0])
def test_a_cold_pair_of_lognormals_of_any_spread(spread):
    model = StandbyModel([LN([np.log(1000.0), spread])] * 2)
    # Twice each life's quantiles, about where the pair's are.
    t = 2000.0 * np.exp(spread * np.array([-4.0, -2.0, -1.0, 0, 1, 2.0, 5]))
    right = np.array([_pair_of_lognormals(spread, x) for x in t]).T
    np.testing.assert_allclose(model.ff(t), right[0], rtol=1e-5)
    np.testing.assert_allclose(model.sf(t), right[1], rtol=1e-5)
    mean = 2000.0 * np.exp(spread**2 / 2.0)
    assert model.mean() == pytest.approx(mean, rel=1e-6)


def test_the_early_failures_of_a_cold_pair_that_were_a_thousand_times_off():
    # On an even grid to the pair's far tail these were 2.3e-3 and 1.25e-3.
    # The second is Weibulls of shape 1/2: the integral of
    # f(u) F(1 - u), F(u) = 1 - exp(-sqrt(u / 500)).
    pair = StandbyModel([LN([np.log(1000.0), 1.5])] * 2)
    assert pair.ff(20.0) == pytest.approx(3.00364e-6, rel=1e-5)
    pair = StandbyModel([W([500.0, 0.5])] * 2)

    def inner(v):
        u = v * v
        return (
            np.exp(-np.sqrt(u / 500.0))
            / np.sqrt(500.0)
            * -np.expm1(-np.sqrt((1.0 - u) / 500.0))
        )

    right = quad(inner, 0.0, 1.0, epsabs=0.0, epsrel=1e-11)[0]
    assert pair.ff(1.0) == pytest.approx(right, rel=1e-5)


# -- offsets, fixed lives, dead on arrival, never failing --------------------


def test_offsets_add_up_exactly():
    # Erlang from 70 on, and nothing before (nor, but for a time's last
    # digits, at the very instant).
    units = [
        Exponential.from_params([0.1], gamma=20.0),
        Exponential.from_params([0.1], gamma=50.0),
    ]
    life = InTurnSurvival(units)
    since = np.array([1e-7, 1e-3, 0.1, 5.0, 50.0, 300.0])
    right = G([2.0, 0.1])
    np.testing.assert_allclose(life.ff(70.0 + since), right.ff(since), 1e-5)
    np.testing.assert_allclose(life.sf(70.0 + since), right.sf(since), 1e-5)
    assert np.all(life.ff(np.array([0.0, 40.0, 69.999])) == 0.0)
    assert life.ff(70.0) < 1e-20
    assert np.all(life.sf(np.array([-1.0, 0.0, 69.999])) == 1.0)
    assert life.mean() == pytest.approx(90.0, rel=1e-6)


def test_two_uniforms_are_a_trapezium():
    # From 2 to 3 hours and then from 0 to 4: the density rises to 1/4 over
    # the first hour from 2, stays there to 6 and falls to 0 at 7.
    life = InTurnSurvival([U([2.0, 3.0]), U([0.0, 4.0])])
    t = np.array([1.0, 2.0, 2.0001, 2.2, 3.0, 4.5, 6.0, 6.9, 6.9999, 7.0, 8.0])
    by = [0, 0, 1.25e-9, 0.005, 0.125, 0.5, 0.875, 0.99875, 1 - 1.25e-9, 1, 1]
    later = [1, 1, 1, 0.995, 0.875, 0.5, 0.125, 1.25e-3, 1.25e-9, 0, 0]
    # (Nothing by 2, but for a time's last digits.)
    np.testing.assert_allclose(life.ff(t), by, rtol=2e-5, atol=1e-20)
    np.testing.assert_allclose(life.sf(t), later, rtol=2e-5, atol=1e-20)


def test_dead_on_arrival_and_never_failing():
    # Of either unit a fifth are dead on arrival and a tenth never fail:
    # the pair fails when both do, at once with 0.04, and else after one
    # life or two.
    unit = Exponential.from_params([0.1], f0=0.2, lfp_p=0.9)
    life = InTurnSurvival([unit, unit])
    t = np.array([0.0, 1e-6, 0.5, 5.0, 20.0, 60.0, 250.0])
    one, two = E([0.1]).ff(t), G([2.0, 0.1]).ff(t)
    failed = 0.04 + 2 * 0.2 * 0.7 * one + 0.49 * two
    np.testing.assert_allclose(life.ff(t), failed, rtol=1e-6)
    np.testing.assert_allclose(life.sf(t), 1.0 - failed, rtol=1e-6)
    assert life.never_fails == pytest.approx(1.0 - 0.81, rel=1e-12)
    assert life.sf(np.inf) == life.never_fails and life.mean() == np.inf
    # At the instant it starts, and before it.
    assert life.ff(0.0) == pytest.approx(0.04, rel=1e-12)
    assert life.ff(-1.0) == 0.0


def test_the_first_to_fail_are_told_from_the_dead_on_arrival():
    # Some of each unit are dead on arrival, and 3% of the arrangements then
    # fail at 0. The next, one in 2e11 in the first hour, are told from them.
    # (The lives are gammas of one rate, and so are their sums.)
    shapes, dead = (3.0, 8.0, 8.0), (0.5, 0.2, 0.3)
    units = [G([a, 1e-3], f0=d) for a, d in zip(shapes, dead)]
    life = InTurnSurvival(units)
    t = np.array([1.0, 10.0, 100.0, 1000.0])
    since = np.zeros(4)
    for alive in list(itertools.product([False, True], repeat=3))[1:]:
        shape = sum(a for a, some in zip(shapes, alive) if some)
        chance = [1.0 - d if some else d for d, some in zip(dead, alive)]
        since += np.prod(chance) * G([shape, 1e-3]).ff(t)
    assert life.ff(0.0) == pytest.approx(0.03, rel=1e-12)
    np.testing.assert_allclose(life.ff(t) - life.ff(0.0), since, rtol=1e-4)


@pytest.mark.parametrize(
    "dead, ever", [(0.486, 0.5), (0.0, 1e-3), (0.0, 0.02)]
)
def test_units_of_which_few_ever_fail_later(dead, ever):
    # Of the units these few fail after 0: the chance that one does later is
    # known to a digit of the many that never will.
    unit, spare = E([0.002], f0=dead, lfp_p=ever), E([0.005])
    life = InTurnSurvival([unit, spare])
    t = np.array([1e-3, 0.1, 10.0, 500.0, 5000.0])
    first, second = np.exp(-0.002 * t), np.exp(-0.005 * t)
    works = (0.005 * first - 0.002 * second) / 0.003
    by = (-0.005 * np.expm1(-0.002 * t) + 0.002 * np.expm1(-0.005 * t)) / 0.003
    by[:2] = 0.002 * 0.005 * t[:2] ** 2 / 2.0 * (1.0 - 0.007 * t[:2] / 3.0)
    failed = (ever - dead) * by - dead * np.expm1(-0.005 * t)
    np.testing.assert_allclose(life.ff(t), failed, rtol=1e-6)
    left = 1.0 - ever + (ever - dead) * works + dead * second
    np.testing.assert_allclose(life.sf(t), left, rtol=1e-6)


@pytest.mark.parametrize("dead", [0.2, 1e-4])
def test_between_the_dead_on_arrival_and_an_offset_nothing_fails(dead):
    # Some first units are dead on arrival, and the others last 100 hours,
    # but no longer in many cases (a gamma of shape 1/9). Before then it is
    # the spares of the dead ones that run, if they are switched in.
    first = Gamma.from_params([1 / 9, 1 / 9000], gamma=100.0, f0=dead)
    spare = W([80.0, 2.0])
    life = InTurnSurvival([first, spare], [0.9], [1.0])
    t = np.array([1e-6, 1.0, 50.0, 99.999])
    failed = dead * (0.1 + 0.9 * spare.ff(t))
    np.testing.assert_allclose(life.ff(t), failed, rtol=1e-6)
    works = 1.0 - dead + dead * 0.9 * spare.sf(t)
    np.testing.assert_allclose(life.sf(t), works, rtol=1e-6)


# -- switches and starts ----------------------------------------------------


@pytest.mark.parametrize("s, p", [(0.9, 1.0), (1.0, 0.7), (0.8, 0.6)])
def test_a_switch_and_a_start_that_may_fail(s, p):
    # Gammas of one rate: the second runs with s p, the third with s p after
    # it or, the second lost, straight after the first.
    units = [G([a, 0.02]) for a in (0.5, 2.0, 3.5)]
    life = InTurnSurvival(units, [s, s], [p, p])
    runs = {
        (0.5,): 1.0 - s * p - s * (1.0 - p) * s * p,
        (0.5, 2.0): s * p * (1.0 - s * p),
        (0.5, 3.5): s * (1.0 - p) * s * p,
        (0.5, 2.0, 3.5): (s * p) ** 2,
    }
    t = np.geomspace(1e-3, 2e3, 12)
    ff = sum(q * G([sum(a), 0.02]).ff(t) for a, q in runs.items())
    sf = sum(q * G([sum(a), 0.02]).sf(t) for a, q in runs.items())
    np.testing.assert_allclose(life.ff(t), ff, rtol=1e-5)
    np.testing.assert_allclose(life.sf(t), sf, rtol=1e-5)
    mean = sum(q * sum(a) / 0.02 for a, q in runs.items())
    assert life.mean() == pytest.approx(mean, rel=1e-6)


def test_a_spare_dead_on_arrival_is_switched_in_all_the_same():
    # The second unit is dead on arrival as often as not. Its switch may
    # fail before that is known, and the third's is then never tried: the
    # rule of the draws.
    units = [E([0.1]), Exponential.from_params([0.1], f0=0.5), E([0.1])]
    model = StandbyModel(units, switching_probability=0.6)
    t = np.array([0.1, 5.0, 40.0, 100.0])
    one, two, three = (G([n, 0.1]).ff(t) for n in (1.0, 2.0, 3.0))
    works = 0.6
    failed = (1.0 - works) * one
    failed += works * (1.0 - works) * (0.5 * one + 0.5 * two)
    failed += works**2 * (0.5 * two + 0.5 * three)
    np.testing.assert_allclose(model.ff(t), failed, rtol=1e-5)
    drawn = model.random(400_000, seed=5)
    for x, q in zip(t, failed):
        assert np.mean(drawn <= x) == pytest.approx(
            q, abs=4.5 * np.sqrt(q * (1.0 - q) / 400_000)
        )


# -- warm spares -------------------------------------------------------------


@pytest.mark.parametrize("dormancy", [1e-9, 0.25, 0.9])
def test_a_warm_exponential_spare(dormancy):
    # The spare is alive when needed at u with exp(-d r u): the pair works
    # at t with exp(-r t) (1 + (1 - exp(-d r t)) / d).
    r, t = 0.01, np.array([1e-3, 1.0, 30.0, 200.0, 2500.0])
    life = InTurnSurvival([E([r]), E([r])], dormancy=dormancy)
    gain = r * t * exprel(-dormancy * r * t)
    np.testing.assert_allclose(life.sf(t), np.exp(-r * t) * (1 + gain), 1e-5)

    def failed(u, x):  # the first at u, and the spare by then or after it
        return r * np.exp(-r * u) * -np.expm1(-r * (x - (1 - dormancy) * u))

    ff = [quad(failed, 0, x, args=(x,), epsabs=0, limit=200)[0] for x in t]
    np.testing.assert_allclose(life.ff(t), ff, rtol=1e-5)


@pytest.mark.parametrize("dormancy", [0.3, 0.8])
def test_a_warm_pair_is_its_integrals(dormancy):
    first, second = W([100.0, 0.7]), LN([4.0, 0.8])
    life = InTurnSurvival([first, second], dormancy=dormancy)

    def integral(tail, t):
        # In u = t v ** 4, which follows the steep start.
        def inner(v):
            u = t * v**4
            return first.df(u) * tail(t - (1 - dormancy) * u) * 4 * t * v**3

        return quad(inner, 0.0, 1.0, epsabs=0.0, epsrel=1e-10, limit=500)[0]

    t = np.array([0.5, 5.0, 60.0, 300.0, 1500.0])
    ff = [integral(second.ff, x) for x in t]
    sf = [float(first.sf(x)) + integral(second.sf, x) for x in t]
    np.testing.assert_allclose(life.ff(t), ff, rtol=1e-5)
    np.testing.assert_allclose(life.sf(t), sf, rtol=1e-5)


def test_an_integral_leaves_nothing_out():
    # What follows has happened or not, so the two chances add up to that of
    # the first in the range: here one that ends far later than it starts,
    # of a life most of whose failures come soon.
    first = tabulated_life(W([300.0, 0.4]))
    second = tabulated_life(LN([6.0, 1.2]))
    t = np.geomspace(1e-9, 1e5, 29)
    for low, high, right in (-np.inf, t, first.by(t)), (t, np.inf, None):
        both = over(first, second, low, high, 0.0, 0.9)
        right = first.later(t) if right is None else right
        np.testing.assert_allclose(both.sum(axis=0), right, rtol=1e-6)
    # Just after an offset, with many dead on arrival long before it.
    late = Weibull.from_params([3.0, 1.75], gamma=200.0, f0=0.4)
    since = np.array([1e-3, 0.1, 5.0])
    t = 200.0 + since
    both = over(tabulated_life(late), second, 0.0, t, t, -1.0)
    right = 0.6 * W([3.0, 1.75]).ff(since)
    np.testing.assert_allclose(both.sum(axis=0), right, rtol=1e-5)


@pytest.mark.parametrize("rate", [1e-3, 0.5])
def test_which_of_two_lives_that_start_steeply_ends_first(rate):
    # Most of what is counted lies within a billionth of the range, where
    # both chances rise as small powers of the time. Of two gamma lives, one
    # ageing slower, the share of the second in what they add up to, by
    # their rates, has a Beta distribution.
    a, b = 1 / 9, 1 / 8
    first, second = tabulated_life(G([a, 1e-3])), tabulated_life(G([b, 0.02]))
    ends = over(first, second, -np.inf, np.array([np.inf]), 0.0, rate)
    x = rate * 0.02 / (rate * 0.02 + 1e-3)
    right = [[betainc(b, a, x)], [betainc(a, b, 1.0 - x)]]
    np.testing.assert_allclose(ends, right, rtol=1e-6)


def test_three_warm_units_very_early():
    # In the first seconds only the first unit has had time to fail, and the
    # arrangement with it where the switch onto the next did not work.
    units = [W([326.0, 0.433]), LN([6.2, 1.2]), G([8.0, 0.02])]
    life = InTurnSurvival(units, [0.8, 0.75], [1.0, 1.0], dormancy=0.9)
    t = np.array([1e-8, 1e-6, 1e-4, 1e-3])
    np.testing.assert_allclose(life.ff(t), 0.2 * units[0].ff(t), rtol=1e-6)


# -- the nodes ---------------------------------------------------------------


def test_the_nodes_read_the_same_distribution():
    unit = W([100.0, 0.8])
    copies = RepeatedStandbyNode(unit, 3)
    spares = StandbyModel([unit] * 3)
    t = np.array([0.01, 10.0, 400.0, 2000.0])
    np.testing.assert_array_equal(copies.sf(t), spares.sf(t))
    np.testing.assert_array_equal(copies.ff(t), spares.ff(t))
    # A single time, a list of them, and an array of any shape.
    assert np.ndim(copies.sf(10.0)) == 0
    assert copies.sf([10.0, 20.0]).shape == (2,)
    assert copies.sf(np.full((2, 3), 10.0)).shape == (2, 3)
    assert copies.mean() == pytest.approx(3.0 * unit.mean(), rel=1e-6)


def test_the_stages_of_a_degrading_part():
    # Gamma stages of one rate: up to the j-th stage's end is a gamma.
    shapes = (0.5, 2.0, 1.5)
    node = DegradingNode(
        [(1.0 - j / 4.0, G([a, 0.01])) for j, a in enumerate(shapes)]
    )
    ends = [G([sum(shapes[: j + 1]), 0.01]) for j in range(3)]
    t = np.array([1.0, 50.0, 300.0, 1500.0, 4000.0])
    stages = node.stage_probabilities(t)
    sf = np.array([end.sf(t) for end in ends])
    np.testing.assert_allclose(stages, np.diff(sf, axis=0, prepend=0), 2e-4)
    np.testing.assert_allclose(stages.sum(axis=0), node.sf(t), rtol=1e-5)
    np.testing.assert_allclose(node.ff(t), ends[-1].ff(t), rtol=1e-5)
    # Early on, the chance of the last stage keeps its digits: F(1, 2.5) less
    # F(1, 4.0) of gammas.
    early = node.stage_probabilities(1.0)[2]
    right = float(ends[1].ff(1.0) - ends[2].ff(1.0))
    assert early == pytest.approx(right, rel=1e-5)


@pytest.mark.parametrize("length", [1.0, 1e-4])
def test_a_stage_far_shorter_than_its_neighbours(length):
    # An exponential stage of an hour, or of a third of a second, between
    # two of 1,000 hours, by their Markov chain (the node) and as tables,
    # against their closed forms.
    a, b, t = 1e-3, 1.0 / length, np.array([1e-3, 1.0, 100.0, 5000.0])
    stages = [E([a]), E([b]), E([a])]
    first = np.exp(-a * t)
    short = a / (b - a) * (first - np.exp(-b * t))
    # Of those past the first, all that are not in the short one or failed.
    last = a * b / (b - a) * (t * first - short / a)
    right = np.array([first, short, last])
    node = DegradingNode([(3 - j, stage) for j, stage in enumerate(stages)])
    np.testing.assert_allclose(node.stage_probabilities(t), right, rtol=1e-7)
    turns = InTurnSurvival(stages)
    found = [turns.running(j, t) for j in range(3)]
    np.testing.assert_allclose(found, right, rtol=1e-5)


def test_a_stage_that_may_never_end():
    # Nine in ten come to the second stage, and stay in it for ever two times
    # in ten: 0.18 are there, however many mean lives later.
    a, ends, stays = 1e-3, 0.9, 0.2
    first = Exponential.from_params([a], lfp_p=ends)
    second = Exponential.from_params([a], lfp_p=1.0 - stays)
    node = DegradingNode([(2, first), (1, second)])
    t = np.array([1.0, 1000.0, 2e4, 7e4, 1e5, 1e6])
    gone = np.exp(-a * t)
    comes = ends * -np.expm1(-a * t)
    right = np.array(
        [
            1.0 - ends + ends * gone,
            stays * comes + ends * (1.0 - stays) * a * t * gone,
        ]
    )
    found = node.stage_probabilities(t)
    np.testing.assert_allclose(found, right, rtol=1e-6)
    np.testing.assert_allclose(found.sum(axis=0), node.sf(t), rtol=1e-6)


def test_a_late_stage_that_may_be_dead_on_arrival():
    # Four exponential stages alike, 30% of the last dead on arrival: a part
    # that has come to it is in it, or has failed at once, from when next to
    # none has come so far.
    a, dead, t = 1e-3, 0.3, np.array([1e-9, 1e-3, 1.0, 100.0, 5000.0])
    stages = [E([a])] * 3 + [Exponential.from_params([a], f0=dead)]
    node = DegradingNode([(4 - j, stage) for j, stage in enumerate(stages)])
    right = (1.0 - dead) * (a * t) ** 3 / 6.0 * np.exp(-a * t)
    found = node.stage_probabilities(t)[3]
    np.testing.assert_allclose(found, right, rtol=1e-5, atol=1e-30)


def test_a_stage_that_empties_and_fills_again():
    # One in ten of the first stages is dead on arrival, and the second one
    # after it is over in hours. The others last 800 hours and more, and one
    # in 1e17 ends in the next hundred: until then none is in the second (to
    # the accuracy standard's 1e-15), and then a few come to be.
    first = Weibull.from_params([2600.0, 12.0], gamma=800.0, f0=0.1)
    second = W([1.0, 2.0])
    turns = InTurnSurvival([first, second])
    assert np.all(turns.running(1, np.array([750.0, 801.0, 900.0])) < 1e-15)
    density = W([2600.0, 12.0]).df
    t = np.array([1300.0, 1600.0, 2000.0])
    right = [
        0.9 * quad(lambda s: density(x - 800.0 - s) * second.sf(s), 0, 10)[0]
        for x in t
    ]
    np.testing.assert_allclose(turns.running(1, t), right, rtol=1e-5)
    # Its table does not follow rounding while there are none.
    assert len(turns._stays[0].times) < 100


def test_a_stage_that_next_to_none_have_come_to_yet():
    # The second stage lasts 22,000 hours at least, and at first ever so few
    # come to the third, whose share in it is told from when it can be. A
    # Weibull life of shape 0.5 is the square of an exponential one.
    late = Weibull.from_params([120.0, 0.5], gamma=22_000.0)
    turns = InTurnSurvival([LN([6.0, 0.1]), late, W([1260.0, 0.7])])

    def in_third(left):
        """Of those with so much time left to the second and the third."""

        def lasts(h):
            left_to_third = max(left - 120.0 * h * h, 0.0)
            return np.exp(-h - (left_to_third / 1260.0) ** 0.7)

        return quad(lasts, 0.0, np.sqrt(left / 120.0))[0]

    def right(t):
        def of_first(z):
            return norm.pdf(z) * in_third(t - 22_000.0 - np.exp(6 + 0.1 * z))

        last = min((np.log(t - 22_000.0) - 6.0) / 0.1, 8.0)
        return quad(of_first, -8.0, last, epsabs=0.0, epsrel=1e-7)[0]

    t = np.array([22_350.0, 22_500.0, 25_000.0])
    found = turns.running(2, t)
    np.testing.assert_allclose(found, [right(x) for x in t], rtol=1e-5)


def test_a_unit_with_only_a_survival_function():
    class SurvivalOnly:
        def __init__(self, model):
            self.model = model

        def sf(self, x):
            return self.model.sf(x)

        def mean(self):
            return self.model.mean()

    w = W([100, 0.8])
    plain = InTurnSurvival([w, w])
    bare = InTurnSurvival([SurvivalOnly(w), SurvivalOnly(w)])
    t = np.array([10.0, 100.0, 400.0])
    np.testing.assert_allclose(bare.sf(t), plain.sf(t), rtol=2e-5)
    # What it says of a small chance of failing is good to its last digit.
    np.testing.assert_allclose(bare.ff(t), plain.ff(t), rtol=2e-5)


def test_chances_that_do_not_add_up_warn():
    # Each table is held to what it cannot tell by itself: here a model's
    # own two functions say different things.
    class Mistaken:
        def sf(self, x):
            return np.exp(-0.01 * np.asarray(x))

        def ff(self, x):
            return 1.001 * -np.expm1(-0.01 * np.asarray(x))

        def mean(self):
            return 100.0

    model = StandbyModel([Mistaken(), E([0.01])])
    with pytest.warns(RuntimeWarning, match="do not add up"):
        model.sf(50.0)


def test_a_life_that_is_not_smooth_warns(monkeypatch):
    # A survival function read to three digits is steps all along.
    class Rounded:
        def sf(self, x):
            return np.round(np.exp(-0.01 * np.asarray(x)), 3)

        def mean(self):
            return 100.0

    monkeypatch.setattr(_tabulated, "_MOST", 200)
    model = StandbyModel([Rounded(), E([0.01])])
    # Each time: whatever is read from the table rests on it.
    for value in (model.sf, model.sf, model.ff, model.df):
        with pytest.warns(RuntimeWarning, match="did not settle"):
            value(50.0)
    with pytest.warns(RuntimeWarning, match="did not settle"):
        model.mean()


def test_a_failure_at_the_last_instant_of_all_is_seen():
    # Units dead on arrival or for ever, two needed, and a spare that lasts
    # 50 h: with one dead it fails as the spare does, and with both at once.
    a, b = 0.1, 0.2
    units = [FixedEventProbability.from_params(p) for p in (a, b)]
    group = StandbyModel([*units, ExactEventTime.from_params(50.0)], k=2)
    t = np.array([0.0, 1.0, 49.0, 50.0, 1000.0])
    right = np.where(t < 50.0, 1.0 - a * b, (1.0 - a) * (1.0 - b))
    np.testing.assert_allclose(group.sf(t), right, rtol=1e-12)
    np.testing.assert_allclose(group.ff(t), 1.0 - right, rtol=1e-12)


@pytest.mark.parametrize("spares, k", [(2, 2), (3, 3), (2, 5)])
def test_the_density_before_a_table_starts_goes_as_the_lives_do(spares, k):
    # Spares that may not start: soonest it fails as the first unit does and
    # no spare starts, long before the first time that is worked out.
    scales, shape, lost = (
        [71.0187, 60.0, 80.0, 66.0, 75.0, 90.0, 55.0],
        2.4,
        0.1,
    )
    units = [W([scale, shape]) for scale in scales[: k + spares]]
    group = StandbyModel(
        units, k=k, dormancy_factor=1.0, start_probability=1.0 - lost
    )
    t = np.array([1e-9, 1e-7, 1e-6])
    rates = sum(shape / x * (t / x) ** (shape - 1.0) for x in scales[:k])
    density = tabulated_life(group).density(t)
    np.testing.assert_allclose(density, lost**spares * rates, rtol=1e-3)


def test_a_group_as_a_spare_of_units_that_fail_at_once_or_never():
    # (Its value was once not a number.)
    group = StandbyModel(
        [W([scale, 2.4]) for scale in (71.0, 60.0, 80.0, 66.0, 75.0, 90.0)],
        k=3,
        dormancy_factor=1.0,
        start_probability=0.9,
    )
    first, last = (FixedEventProbability.from_params(p) for p in (0.07, 0.2))
    units = [first, ExactEventTime.from_params(53.0), group, W([57, 20]), last]
    chances = {"switching_probability": 0.9, "start_probability": 0.9}
    system = StandbyModel(units, dormancy_factor=1.0, **chances)
    t, draws = np.array([10.0, 50.0, 60.0, 100.0]), system.random(10**5, 1)
    seen = np.mean(draws[:, None] > t, axis=0)
    error = np.sqrt(seen * (1.0 - seen) / len(draws))
    assert np.all(np.abs(system.sf(t) - seen) < 5.0 * error)
