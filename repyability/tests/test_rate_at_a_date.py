"""How fast the availability changes, and how often a unit fails, at the very
instant it is replaced, tested or back from a repair
(``RepairableRBD.availability_rate``, ``failure_frequency``): as just after
it. Where many of the units that go in, or come out, at that instant fail, or
are back, almost at once, there is no such rate, and none is given."""

import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD

E = surv.Exponential.from_params
FIXED = surv.ExactEventTime.from_params
G = surv.Gamma.from_params
W = surv.Weibull.from_params


@pytest.fixture(autouse=True)
def nothing_out_of_numpy():
    """No warning of numpy's gets out."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def alone(life, repair, **options):
    return RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": life, "repairability": repair, **options}},
    )


def replaced(life, repair, age, takes, **options):
    kept = {"policy": "age", "interval": age, "duration": takes}
    return alone(life, repair, preventive=kept, **options)


@pytest.mark.parametrize("takes", ["instant", FIXED([2.0])])
@pytest.mark.parametrize("scale", [100.0, 500.0])
@pytest.mark.parametrize("shape", [1.0, 1.1, 1.5, 2.0])
def test_at_a_replacement_age(shape, scale, takes):
    """As the first unit comes to its age its failures come no more; and with a
    replacement in no time a new one's do, for each that got there."""
    age, life = 200.0, W([scale, shape])
    plant = replaced(life, E([0.5]), age, takes)
    since = np.array([-(2.0**-32), 0.0, 2.0**-32])
    first, there = float(life.df(age)), float(life.sf(age))
    fails = first * np.array([0.0, -1.0, -1.0])
    if takes == "instant":
        new = life.df(np.maximum(since, 1e-300)) * there
        fails += np.where(since >= 0.0, new, 0.0)
    often = plant.failure_frequency(age + since)
    np.testing.assert_allclose(often - often[0], fails, atol=1e-4 * first)
    rate = plant.availability_rate(age + since).rate
    np.testing.assert_allclose(rate[0] - rate, fails, atol=1e-4 * first)
    # (Whatever other times are asked for.)
    assert plant.availability_rate(age).rate == pytest.approx(rate[1], 1e-9)


@pytest.mark.parametrize("takes", ["instant", FIXED([2.0]), E([0.5])])
def test_at_the_age_of_units_that_may_be_dead_on_arrival(takes):
    plant = replaced(W([300.0, 1.5], f0=0.1), E([0.25]), 100.0, takes)
    dates = np.array([100.0, 102.0, 200.0])
    rate = plant.availability_rate(dates).rate
    soon = plant.availability_rate(dates + 1e-6).rate
    np.testing.assert_allclose(rate, soon, 1e-4)
    often = plant.failure_frequency(dates)
    np.testing.assert_allclose(
        often, plant.failure_frequency(dates + 1e-6), 1e-4
    )


@pytest.mark.parametrize("before, after", [(2.5, 1.5), (1.5, 2.0), (2, 2)])
def test_after_an_upgrade_between_replacements(before, after):
    """The few in a repair as the upgrade falls due come to their age later
    than the rest, by what is left of it: at a rate, from the very instant
    that the rest do."""
    plant = replaced(
        W([500.0, before]),
        E([0.5]),
        200.0,
        FIXED([2.0]),
        upgrade={"at": 300.0, "reliability": W([900.0, after])},
    )
    dates = np.array([200.0, 202.0, 300.0, 302.0, 500.0, 502.0, 704.0])
    rate = plant.availability_rate(dates).rate
    soon = plant.availability_rate(dates + 2.0**-32).rate
    np.testing.assert_allclose(rate, soon, 1e-4)


@pytest.mark.parametrize("shape", [1.1, 1.5])
def test_kept_in_service_through_an_upgrade(shape):
    """One rate at a replacement, whatever later times are asked for."""
    kept = {
        "at": 250.0,
        "reliability": W([900.0, 2.0]),
        "replace_in_service": False,
    }
    plant = replaced(
        W([500.0, shape]), E([0.5]), 200.0, "instant", upgrade=kept
    )
    dates = np.array([400.0, 600.0])
    rate = plant.availability_rate(np.append(dates, 5000.0)).rate[:2]
    for date, given in zip(dates, rate):
        own = plant.availability_rate(date).rate
        assert given == pytest.approx(own, 1e-5)
    soon = plant.availability_rate(dates + 2.0**-32).rate
    np.testing.assert_allclose(rate, soon, 1e-4)


def test_a_moment_after_a_test():
    """Units of two modes, one of a scale far shorter than the time between
    tests, that a test finds and mends in no time: until the next, the first
    unit and those put in at the test fail, and no more happens. (A step back
    from a moment after the test would be before it.)"""
    share, one, other = 0.3, W([26.0, 1.004]), W([152.0, 3.3])
    life = surv.MixtureModel.from_params(
        surv.Weibull, [[26.0, 1.004], [152.0, 3.3]], [share, 1.0 - share]
    )
    plant = alone(life, "instant", inspection={"interval": 100.0})

    def fails(age):
        return share * one.df(age) + (1.0 - share) * other.df(age)

    failed = share * one.ff(100.0) + (1.0 - share) * other.ff(100.0)
    dates = 100.0 * (1.0 + 10.0 ** np.arange(-13.5, -1.0))
    since = dates - 100.0
    expected = -(fails(dates) + failed * fails(since))
    rate = plant.availability_rate(dates).rate
    np.testing.assert_allclose(rate, expected, 1e-9)


def test_as_a_guaranteed_life_and_a_fixed_repair_end():
    """Every unit works until 100 hours, and then fails at a constant rate; the
    first of them are back at 105, and cannot fail again until 205."""
    plant = alone(E([0.01], gamma=100.0), FIXED([5.0]))
    dates = np.array([100.0, 105.0])
    still = np.exp(-0.01 * 5.0)
    np.testing.assert_allclose(
        plant.failure_frequency(dates), [0.01, 0.01 * still], 1e-6
    )
    np.testing.assert_allclose(
        plant.availability_rate(dates).rate, [-0.01, 0.01 - 0.01 * still], 1e-6
    )


@pytest.mark.parametrize("shape", [0.7, 0.95, 1.0, 1.1, 1.5, 2.0])
def test_as_the_first_fixed_repair_ends(shape):
    """Units of 20 hours' repairs: at 20 those that failed as they went in are
    back, at the rate that the life starts to end at (without bound, for a
    shape under 1), and none has failed again."""
    life = W([790.0, shape])
    plant = alone(life, FIXED([20.0]))
    fails = float(life.df(20.0))
    assert plant.failure_frequency(20.0) == pytest.approx(fails, 1e-6)
    if shape < 1.0:
        with pytest.warns(UserWarning, match="has no rate at 20"):
            assert np.isnan(plant.availability_rate(20.0).rate)
        return
    back = 1.0 / 790.0 if shape == 1.0 else 0.0
    rate = plant.availability_rate(20.0).rate
    assert rate == pytest.approx(back - fails, abs=1e-5 * fails)


@pytest.mark.parametrize("sure", [0.0, 7.0])
def test_as_a_second_unit_can_first_fail_and_be_back(sure):
    """Units of a guaranteed life and then one of shape 1/2, and of 20 hours'
    repairs. Two such lives end, one after the other, at the rate ``integral
    of f(u) f(y - u) du``, which is that of ``exp(-(y / scale) ** 0.5 *
    (sin(a) + cos(a))) / (2 scale)`` over the angles ``a`` to a right one: so
    it starts at ``pi / (4 scale)``."""
    scale, takes = 790.0, 20.0
    one = W([scale, 0.5]).df
    nodes, weights = np.polynomial.legendre.leggauss(30)
    angles = 0.25 * np.pi * (1.0 + nodes)

    def two(y):
        far = np.sqrt(np.maximum(y, 0.0) / scale)
        each = np.exp(-np.outer(far, np.sin(angles) + np.cos(angles)))
        ends = 0.25 * np.pi * (each @ weights) / (2.0 * scale)
        return np.where(y >= 0.0, ends, 0.0)

    plant = alone(W([scale, 0.5], gamma=sure), FIXED([takes]))
    again = takes + 2.0 * sure
    since = np.array([0.0, 1e-6, 1e-3, 0.02, takes])
    fails = one(takes + sure + since) + two(since)
    often = plant.failure_frequency(again + since)
    np.testing.assert_allclose(often, fails, 1e-6)
    # (As the first are back, just then if none is guaranteed, without bound.)
    some = since + sure > 0.0
    since, fails = since[some], fails[some]
    back = one(sure + since) + two(since - takes)
    rate = plant.availability_rate(again + since).rate
    np.testing.assert_allclose(rate, back - fails, 1e-6, 1e-6 * max(fails))


@pytest.mark.parametrize(
    "plant, date, soon",
    [
        # New units fail without bound as they go in, or
        (replaced(W([500.0, 0.7]), E([0.5]), 200.0, "instant"), 200.0, "inf"),
        # as the last of a replacement's two hours is over.
        (
            replaced(W([500.0, 0.7]), E([0.5]), 200.0, FIXED([2.0])),
            202.0,
            "inf",
        ),
        # Failures found by a test are back without bound as they start.
        (
            alone(
                W([900.0, 1.5]),
                G([0.8, 0.4]),
                inspection={"interval": 80.0, "duration": FIXED([1.5])},
            ),
            81.5,
            "some",
        ),
    ],
    ids=["replaced in no time", "after a replacement", "found by a test"],
)
def test_there_is_no_rate_where_it_has_no_bound(plant, date, soon):
    x = np.array([0.5 * date, date, date + 5.0])
    with pytest.warns(UserWarning, match="has no rate at") as said:
        rate = plant.availability_rate(x).rate
    text = str(said[0].message)
    assert f"no rate at {date:g}, given as nan" in text and "'a'" in text
    assert np.isnan(rate[1]) and np.all(np.isfinite(rate[[0, 2]]))
    others = plant.availability_rate(x[[0, 2]]).rate
    np.testing.assert_allclose(rate[[0, 2]], others, 1e-9)
    # Failures have a rate, without bound where they are what has none.
    often = plant.failure_frequency(x)
    assert np.isinf(often[1]) if soon == "inf" else np.isfinite(often[1])
    assert np.all(np.isfinite(often[[0, 2]]))


def test_what_comes_without_bound_and_goes_as_fast():
    """As a replacement of two hours starts, the dead ones among the units put
    in before are back at a rate without bound, and as many more come to be
    replaced: how often a unit fails is what it is just after."""
    plant = replaced(
        W([300.0, 1.5], f0=0.1), G([0.8, 0.2]), 100.0, FIXED([2.0])
    )
    soon = np.array([0.0, 1e-9, 1e-6])
    often = plant.failure_frequency(100.0 + soon)
    np.testing.assert_allclose(often[1:], often[0], 1e-4)
    assert plant.failure_frequency(102.0) == np.inf


def test_at_the_age_of_a_unit_that_starts_down():
    """Back at once, at the rate at which its repair ends, it comes to its
    age as fast, if it lives so long."""
    fails, mends, age = 1 / 400, 0.1, 73.40625
    plant = replaced(E([fails]), E([mends]), age, E([0.5]))
    state = {"a": NodeState(alive=False, down_for=13.8)}
    up = mends / (mends + fails) * (1 - np.exp(-(mends + fails) * age))
    before = mends * (1 - up) - fails * up
    due = mends * np.exp(-fails * age)
    rate = plant.availability_rate(
        age * np.array([1 - 2.0**-40, 1.0, 1 + 2.0**-40]), state=state
    ).rate
    right = before - np.array([0, due, due])
    np.testing.assert_allclose(rate, right, rtol=1e-5, atol=1e-5 * fails)


@pytest.mark.parametrize("kept", [None, 80.0], ids=["left", "replaced"])
def test_as_a_guaranteed_life_ends_of_units_that_may_be_dead(kept):
    """Of those put in new at 0, all that were not dead on arrival can fail
    from then on."""
    sure, fails, dead = 22.34375, 0.00086, 0.0823
    options = {}
    if kept is not None:
        options["preventive"] = {"interval": kept, "duration": E([0.5])}
    plant = alone(E([fails], gamma=sure, f0=dead), E([0.016]), **options)
    since = np.array([-(2.0**-32), 0.0, 2.0**-32])
    more = fails * (1 - dead) * np.array([0.0, 1.0, 1.0])
    rate = plant.availability_rate(sure + since).rate
    np.testing.assert_allclose(rate[0] - rate, more, atol=1e-5 * fails)
    often = plant.failure_frequency(sure + since)
    np.testing.assert_allclose(often - often[0], more, atol=1e-5 * fails)


@pytest.mark.parametrize("fails", [1 / 400, 1 / 90])
def test_the_replacement_after_an_upgrade_on_any_date(fails):
    """The units put in at the upgrade, and those back from a repair just
    after it, come to their age at the same date: which the upgrade's and the
    age together, rounded, may be a last digit from."""
    at, age, mends, ends = 335.928892850132, 429.6140113577655, 0.0174, 0.5
    date, short = at + age, 2.0**-30
    assert date - at < age
    plant = replaced(
        E([1 / 300]),
        E([mends]),
        age,
        E([ends]),
        upgrade={"at": at, "reliability": E([fails])},
    )
    dates = [date - short, date, date + short]
    rate = plant.availability_rate(dates).rate
    np.testing.assert_allclose(rate[1], rate[2], 1e-6)
    # What comes to it is what the upgrade puts in, of the units that were up
    # then, and the repairs under way then.
    up = plant.point_availability(at * (1 - 2.0**-40))
    due = (ends * up + mends * (1 - up)) * np.exp(-fails * age)
    np.testing.assert_allclose(rate[0] - rate[1], due, 1e-5)


#: What each kind of work done at every 100 h is given as, and the share of
#: the units that are off line for it: at an age, those that have come to it;
#: of those repaired once a test finds them failed, those that have.
AT_100 = {
    "at an age": (
        lambda takes: {"preventive": {"interval": 100.0, "duration": takes}},
        lambda life: life.sf(100.0),
    ),
    "on dates": (
        lambda takes: {
            "preventive": {
                "policy": "block",
                "interval": 100.0,
                "duration": takes,
            }
        },
        lambda life: 1.0,
    ),
    "a test": (
        lambda takes: {"inspection": {"interval": 100.0, "duration": takes}},
        lambda life: 1.0,
    ),
    "a repair": (
        lambda takes: {
            "inspection": {"interval": 100.0},
            "repairability": takes,
        },
        lambda life: life.ff(100.0),
    ),
}


@pytest.mark.parametrize("sure", [2.0, 2.3])
@pytest.mark.parametrize("work", AT_100)
def test_as_work_of_a_least_length_can_first_be_over(work, sure):
    """The units are back at the rate at which it ends, from the very instant
    at which it can: also where 100 h from it is a rounding less than the
    least it takes, as at 102.3 h."""
    life, ends = W([300.0, 1.5]), 0.5
    given, share = AT_100[work]
    spec = {"reliability": life, "repairability": "instant"}
    spec.update(given(E([ends], gamma=sure)))
    plant = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    since = np.array([-(2.0**-32), 0.0, 2.0**-32])
    rate = plant.availability_rate(100.0 + sure + since).rate
    back = ends * float(np.ravel(share(life))[0])
    np.testing.assert_allclose(
        rate - rate[0], [0.0, back, back], 1e-5, 1e-6 * back
    )
    # (Whatever other times are asked for.)
    alone = plant.availability_rate(100.0 + sure).rate
    assert alone == pytest.approx(rate[1], 1e-9)
