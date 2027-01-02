"""The first failure of systems with tests at an interval and planned
replacements (``_first_failure_dates``), each against another way to the same
value: closed forms, every outcome of each interval between tests followed by
hand, a chain written out, units followed cell by cell of their ages, and the
simulation."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm

from repyability import (
    BetaFactor,
    CCFGroup,
    NodeState,
    PerfectReliability,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import _joint_stages
from repyability.rbd._phase_type import NotSettled

E = surv.Exponential.from_params
W = surv.Weibull.from_params
G = surv.Gamma.from_params
LN = surv.LogNormal.from_params
FIXED = surv.ExactEventTime.from_params

RTOL = 1e-3


def spec(life, repair="instant", **more):
    return {"reliability": life, "repairability": repair, **more}


def by_age(interval, **more):
    return {"preventive": {"interval": interval, **more}}


def block(interval, **more):
    return by_age(interval, policy="block", **more)


def by_dates(times):
    return {"preventive": {"replace_at": times}}


def checked(interval, **more):
    return {"inspection": {"interval": interval, **more}}


def beside(units, needed=1, **options):
    names = "abcd"[: len(units)]
    return RepairableRBD(
        [("s", n) for n in names] + [(n, "t") for n in names],
        dict(zip(names, units)),
        k={"t": needed} if needed > 1 else None,
        **options,
    )


def in_a_row(units, **options):
    names = "abcd"[: len(units)]
    return RepairableRBD(
        list(zip("s" + names, names + "t")),
        dict(zip(names, units)),
        **options,
    )


def apart(given, right):
    """The most of the lesser of failing and not that ``given`` is off by."""
    given, right = np.asarray(given), np.asarray(right)
    return np.max(np.abs(given - right) / np.minimum(right, 1.0 - right))


# -- closed forms -------------------------------------------------------------


def test_two_tested_together_by_hand():
    # Failures at random, found at each test and mended at once: the system
    # fails in an interval if both do, whatever happened before.
    rate, T = 1e-4, 1000.0
    unit = spec(E([rate]), **checked(T))
    x = np.array([0.0, 1.0, 500.0, 1000.0, 1000.1, 3500.0, 1e5, 1e7])
    both = -np.expm1(-rate * (x % T))
    lasts = (1.0 - (1 - math.exp(-rate * T)) ** 2) ** (x // T) * (1 - both**2)
    rbd = beside([unit, unit])
    given = rbd.first_failure_sf(x)
    assert given == pytest.approx(lasts, rel=1e-11)
    one = quad(lambda t: 1 - (1 - math.exp(-rate * t)) ** 2, 0, T)[0]
    mean = one / (1 - math.exp(-rate * T)) ** 2
    assert rbd.mean_time_to_first_failure() == pytest.approx(mean, rel=1e-10)


def test_a_small_chance_keeps_its_digits():
    life = W([1000.0, 2.5])
    pair = beside([spec(life, **checked(200.0))] * 2)
    for x in (0.1, 1.0, 20.0):
        failed = 1.0 - pair.first_failure_sf(x)
        right = float(life.ff(x)) ** 2
        # (The chance of none is told to the last bit of 1.)
        assert abs(failed - right) <= RTOL * right + 1e-15


def test_one_replaced_at_an_age_is_new_each_time():
    life, T = W([1000.0, 2.5]), 600.0
    alone = in_a_row([spec(life, G([2, 0.1]), **by_age(T))])
    x = np.array([10.0, 599.0, 600.0, 1500.0, 1e4])
    left = life.sf(T) ** (x // T) * life.sf(x % T)
    assert alone.first_failure_sf(x) == pytest.approx(left, rel=1e-12)
    mean = quad(life.sf, 0, T)[0] / life.ff(T)
    assert alone.mean_time_to_first_failure() == pytest.approx(mean, rel=1e-8)


def test_one_whose_replacement_takes_time_is_not_failed_by_it():
    life, T, D = W([1000.0, 2.5]), 600.0, 50.0
    alone = in_a_row([spec(life, E([0.1]), **by_age(T, duration=FIXED([D])))])
    x = np.array([300.0, 620.0, 700.0, 1249.0, 1251.0, 2000.0])
    into = x % (T + D)
    left = life.sf(T) ** (x // (T + D)) * life.sf(np.minimum(into, T))
    assert apart(alone.first_failure_sf(x), left) <= RTOL
    mean = (quad(life.sf, 0, T)[0] + D * life.sf(T)) / life.ff(T)
    assert alone.mean_time_to_first_failure() == pytest.approx(mean, rel=RTOL)


def test_in_a_row_in_no_time_each_by_itself():
    a, b, c = W([1000.0, 2.5]), W([4000.0, 2.0]), W([3000.0, 2.0], f0=0.01)
    line = in_a_row(
        [
            spec(a, E([0.1]), **by_age(600.0)),
            spec(b, E([0.1]), **checked(100.0)),
            spec(c, E([0.1]), **block(300.0)),
        ]
    )

    def lasts(x):
        return (
            a.sf(600.0) ** (x // 600.0)
            * a.sf(x % 600.0)
            * b.sf(x)
            * c.sf(300.0) ** (x // 300.0)
            * c.sf(x % 300.0)
        )

    x = np.array([0.0, 200.0, 300.0, 1300.0, 5000.0])
    assert line.first_failure_sf(x) == pytest.approx(lasts(x), rel=1e-11)
    mean = sum(
        quad(lasts, 300.0 * k, 300.0 * (k + 1) * (1 - 1e-14))[0]
        for k in range(60)
    )
    assert line.mean_time_to_first_failure() == pytest.approx(mean, rel=1e-7)


# -- units that wear, tested on the same dates: every outcome by hand ---------


def by_intervals(lives, T, intervals):
    """The chance that two units, tested every ``T`` and mended at once when
    found failed, have not both failed in one interval, after each: by how
    many intervals old each is (rows, columns)."""
    ages = T * np.arange(intervals + 1)
    f, g = (
        1.0 - np.nan_to_num(life.sf(ages + T) / life.sf(ages))
        for life in lives
    )
    chance, out = np.zeros((intervals + 1,) * 2), []
    chance[0, 0] = 1.0
    for _ in range(intervals):
        after = np.zeros_like(chance)
        after[1:, 1:] = (chance * np.outer(1 - f, 1 - g))[:-1, :-1]
        after[0, 1:] = (chance * np.outer(f, 1 - g)).sum(axis=0)[:-1]
        after[1:, 0] = (chance * np.outer(1 - f, g)).sum(axis=1)[:-1]
        chance = after
        out.append(chance.sum())
    return np.array(out)


def test_two_that_wear_tested_together_by_hand():
    lives, T = [W([1000.0, 2.5]), W([1500.0, 1.6])], 200.0
    pair = beside([spec(life, **checked(T)) for life in lives])
    x = T * np.arange(1, 26)
    right = by_intervals(lives, T, 25)
    assert apart(pair.first_failure_sf(x), right) <= 2e-4
    # (Far ahead, by cycles taken together, each by itself.)
    pair = beside([spec(W([1000.0, 2.5]), **checked(100.0))] * 2)
    right = by_intervals([W([1000.0, 2.5])] * 2, 100.0, 350)
    for k in (90, 200, 350):
        assert apart(pair.first_failure_sf(100.0 * k), right[k - 1]) <= 2e-4


# -- failures at random: the chain written out --------------------------------


def test_tests_that_miss_and_take_time_against_the_chain_written_out():
    # Each unit is up (0), failed and unseen until the next test (1) or the
    # next full one (2), in repair (3), or off line for a test, working (4) or
    # failed (5). They are tested one after the other; one that fails while
    # the other is not up is the system's failure, the last state.
    rates, mend, covers = (1e-3, 2e-3), 0.05, 0.6
    T, full, takes, firsts = 300.0, 900.0, 20.0, (300.0, 150.0)
    size, eye = 6, np.eye(6)
    q = np.zeros((size**2 + 1, size**2 + 1))
    for i in range(size):
        for j in range(size):
            for unit, own, other in ((0, i, j), (1, j, i)):

                def to(state):
                    here = (state, j) if unit == 0 else (i, state)
                    return here[0] * size + here[1]

                s = i * size + j
                if own == 0:
                    for state, share in ((1, covers), (2, 1 - covers)):
                        q[s, to(state) if other == 0 else -1] += (
                            share * rates[unit]
                        )
                if own == 3:
                    q[s, to(0)] += mend
    q -= np.diag(q.sum(axis=1))

    def moved(unit, goes):
        one = np.eye(size)[[goes.get(state, state) for state in range(size)]]
        out = np.eye(size**2 + 1)
        out[:-1, :-1] = np.kron(*((one, eye) if unit == 0 else (eye, one)))
        return out

    dates = []
    for unit, first in enumerate(firsts):
        # (With no offset the full tests are at multiples of their interval;
        # with one, at it and every so often after.)
        zero = 0.0 if first == T else first
        for t in first + T * np.arange(12):
            goes = {0: 4, 1: 5}
            if (t - zero) % full == 0.0:
                goes[2] = 5
            dates.append((t, moved(unit, goes)))
            dates.append((t + takes, moved(unit, {4: 0, 5: 3})))
    dates.sort(key=lambda date: date[0])
    pair = beside(
        [
            spec(
                E([rate]),
                E([mend]),
                **checked(
                    T,
                    duration=FIXED([takes]),
                    coverage=covers,
                    full_test=full,
                    **({} if first == T else {"offset": first}),
                ),
            )
            for rate, first in zip(rates, firsts)
        ]
    )
    x = np.array([100.0, 160.0, 310.0, 700.0, 1500.0, 3000.0])
    right = []
    for t in x:
        row, now = np.eye(size**2 + 1)[0], 0.0
        for at, by in dates:
            if at > t:
                break
            row, now = row @ expm(q * (at - now)) @ by, at
        right.append(1.0 - (row @ expm(q * (t - now)))[-1])
    assert pair.first_failure_sf(x) == pytest.approx(right, rel=1e-10)


# -- replaced at an age: a unit followed cell by cell of its ages -------------


def by_cells(life, other, mend, T, takes, x, step):
    """One unit of ``life`` replaced at the age ``T`` in the time ``takes``,
    beside another that fails at the rate ``other``, both mended at the rate
    ``mend``: the chance of no failure by each time. The first's age moves a
    cell at each step, the other's moves halved about it."""
    ages = np.arange(round((T + takes) / step)) * step
    on = ages < T - step / 2  # (and then off line)
    lasts = np.ones(len(ages))
    lasts[on] = life.sf(ages[on] + step) / life.sf(ages[on])
    fails = -math.expm1(-other * step / 2)
    mended = -math.expm1(-mend * step / 2)
    # The first by its age, with the other up and with it in repair; and the
    # first in repair, the other up.
    both, alone, down = np.zeros(len(ages)), np.zeros(len(ages)), 0.0
    both[0] = 1.0

    def half(both, alone, down):
        failed, back = fails * both, mended * alone
        return (
            both - failed + back,
            alone - back + failed * on,
            down * (1.0 - fails),
        )

    out, ends = [], [round(each / step) for each in x]
    for k in range(1, max(ends) + 1):
        both, alone, down = half(both, alone, down)
        failed = (both * (1.0 - lasts)).sum()
        back = down * -math.expm1(-mend * step)
        both, alone = (np.roll(each * lasts, 1) for each in (both, alone))
        both[0] += back
        down += failed - back
        both, alone, down = half(both, alone, down)
        if k in ends:
            out.append(both.sum() + alone.sum() + down)
    return np.array(out)


def test_replaced_at_an_age_against_its_ages_followed_cell_by_cell():
    life, other, mend, T, takes = W([1000.0, 2.5]), 5e-4, 0.05, 600.0, 24.0
    pair = beside(
        [
            spec(life, E([mend]), **by_age(T, duration=FIXED([takes]))),
            spec(E([other]), E([mend])),
        ]
    )
    x = np.array([300.0, 612.0, 1000.0, 2400.0, 6000.0])
    coarse, fine = (
        by_cells(life, other, mend, T, takes, x, step) for step in (1.0, 0.5)
    )
    right = 2.0 * fine - coarse
    assert apart(coarse, fine) < 0.02  # (the cells do follow it)
    assert apart(pair.first_failure_sf(x), right) <= RTOL


# -- against the simulation ---------------------------------------------------

WEARS, MENDED = W([1000.0, 2.5]), LN([2.5, 0.8])
SYSTEMS = {
    "at an age": lambda: beside([spec(WEARS, MENDED, **by_age(600.0))] * 2),
    "at an age, in a time that varies": lambda: beside(
        [
            spec(WEARS, MENDED, **by_age(600.0, duration=LN([3, 0.5]))),
            spec(E([0.001]), E([0.05])),
        ]
    ),
    "two ages": lambda: beside(
        [
            spec(WEARS, MENDED, **by_age(600.0)),
            spec(W([1500.0, 2.0]), G([2, 0.1]), **by_age(450.0)),
        ]
    ),
    "on dates": lambda: beside([spec(WEARS, MENDED, **block(500.0))] * 2),
    "on dates, off line together": lambda: beside(
        [spec(WEARS, MENDED, **block(500.0, duration=FIXED([30.0])))] * 2
    ),
    "on dates, in a time that varies": lambda: beside(
        [spec(WEARS, MENDED, **block(500.0, duration=G([2, 0.05])))] * 2
    ),
    "at given times": lambda: beside(
        [spec(WEARS, MENDED, preventive={"replace_at": [300.0, 700.0]})] * 2
    ),
    "tested, one after the other": lambda: beside(
        [
            spec(WEARS, MENDED, **checked(200.0)),
            spec(WEARS, **checked(200.0, offset=100.0)),
        ]
    ),
    "tested off line": lambda: beside(
        [spec(WEARS, MENDED, **checked(200.0, duration=FIXED([8.0])))] * 2
    ),
    "tested in a time that varies": lambda: beside(
        [spec(WEARS, E([0.05]), **checked(200.0, duration=E([0.1])))] * 2
    ),
    "tests that miss": lambda: beside(
        [spec(WEARS, MENDED, **checked(200.0, coverage=0.6, full_test=800.0))]
        * 2
    ),
    "some dead on arrival": lambda: beside(
        [spec(W([1000, 2.5], f0=0.05), MENDED, **checked(200.0))] * 2
    ),
    "some dead on arrival, on dates": lambda: beside(
        [spec(W([1000, 2.5], f0=0.05), MENDED, **block(400.0))] * 2
    ),
    "some never fail": lambda: beside(
        [spec(W([1000, 2.5], lfp_p=0.7), MENDED, **block(600.0))] * 2
    ),
    "a guaranteed life": lambda: beside(
        [spec(W([800, 2], gamma=300), MENDED, **block(700.0))] * 2
    ),
    "one of three": lambda: beside(
        [spec(WEARS, E([0.05]), **block(600.0))] * 3
    ),
    "each its own, two of three": lambda: beside(
        [
            spec(WEARS, MENDED, **by_age(600.0)),
            spec(WEARS, MENDED, **checked(150.0)),
            spec(E([0.001]), E([0.05])),
        ],
        2,
    ),
    "in a row, one off line at times": lambda: in_a_row(
        [
            spec(WEARS, MENDED, **block(300.0, duration=FIXED([24.0]))),
            spec(E([1 / 1500]), MENDED),
        ]
    ),
    "a shared cause that tests miss": lambda: beside(
        [
            spec(E([0.001]), **checked(300.0, coverage=0.7, full_test=900.0)),
            spec(E([0.001]), **checked(300.0, coverage=0.7, full_test=900.0)),
        ],
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
    ),
    "shocks": lambda: beside(
        [spec(WEARS, MENDED, **checked(300.0))] * 2,
        ccf_groups=[CCFGroup(["a", "b"], Shocks(0.0005, 0.5))],
    ),
    "beside a standby group": lambda: beside(
        [
            spec(E([0.002]), E([0.05]), standby={}),
            spec(WEARS, MENDED, **by_age(600.0)),
        ]
    ),
    "from their ages": lambda: beside(
        [spec(WEARS, MENDED, **checked(200.0))] * 2
    ),
    "from halfway to the next date": lambda: beside(
        [spec(WEARS, MENDED, **block(500.0, duration=FIXED([30.0])))] * 2
    ),
    "from its replacement": lambda: beside(
        [
            spec(WEARS, MENDED, **by_age(600.0, duration=FIXED([24.0]))),
            spec(E([0.001]), E([0.05])),
        ]
    ),
    "from a date that is due": lambda: beside(
        [spec(WEARS, MENDED, **block(500.0))] * 2
    ),
}
STATES = {
    "from their ages": {
        "a": NodeState(age=700.0, since_scheduled=150.0),
        "b": NodeState(alive=False, down_for=3.0, since_scheduled=20.0),
    },
    "from halfway to the next date": {
        "b": NodeState(age=250.0, since_scheduled=250.0)
    },
    "from its replacement": {
        "a": NodeState(alive=False, maintenance=True, down_for=5.0)
    },
    "from a date that is due": {
        "a": NodeState(age=300.0, since_scheduled=500.0),
        "b": NodeState(age=0.0, start_probability=0.3, since_scheduled=100.0),
    },
}


#: Where so many leave at an age all but together, a time near that is told
#: less closely, and is refused at 1e-3.
LOOSER = {"at an age, in a time that varies": 2e-2}


@pytest.mark.parametrize("case", sorted(SYSTEMS))
def test_against_the_simulation(case):
    rbd, state = SYSTEMS[case](), STATES.get(case)
    x, count = np.array([300.0, 1200.0, 3000.0]), 4_000
    given = rbd.first_failure_sf(x, state=state, rtol=LOOSER.get(case, RTOL))
    drawn = rbd.first_failure_sf(
        x, state=state, method="simulate", mc_samples=count, seed=3
    )
    spread = np.sqrt(given * (1.0 - given) / count)
    # (Where next to none fails, as few as chance has it.)
    assert np.all(np.abs(drawn - given) <= 5.0 * spread + 3.0 / count)
    route = rbd.analysis_routes()["first_failure_sf"]
    assert (route.route, route.solver) == ("numerical", "dates")


# -- the mean, units of time, and what is refused -----------------------------


@pytest.mark.parametrize(
    "case",
    [
        "on dates",
        "tested off line",
        "some dead on arrival",
        "shocks",
        "at given times",
        "at an age, in a time that varies",
    ],
)
def test_the_mean_is_what_the_chance_of_none_adds_up_to(case):
    rbd = SYSTEMS[case]()
    mean = rbd.mean_time_to_first_failure()
    if case == "at an age, in a time that varies":
        # (Its dates are lost with the first units. All but at random then.)
        x = np.append(np.linspace(0.0, 5000.0, 1001)[1:] - 2.5, 5000.0)
        lasts = rbd.first_failure_sf(x, rtol=5e-2)
        ahead = rbd.first_failure_sf([5000.0, 9000.0], rtol=5e-2)
        rate = -math.log(ahead[1] / ahead[0]) / 4000.0
        summed = lasts[:-1].sum() * 5.0 + lasts[-1] / rate
        assert summed == pytest.approx(mean, rel=2e-2)
        return
    # (From six times the mean on as at random, as it all but is by then.)
    edges = np.linspace(0.0, 6.0 * mean, 1201)
    at = 0.5 * (edges[1:] + edges[:-1])
    lasts = rbd.first_failure_sf(np.append(at, edges[-1]))
    summed = lasts[:-1].sum() * edges[1] + lasts[-1] * mean
    assert summed == pytest.approx(mean, rel=2e-3)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_no_unit_of_time_changes_it(unit):
    def pair(u):
        return beside(
            [
                spec(W([1000 * u, 2.5]), E([0.05 / u]), **block(500.0 * u)),
                spec(W([900 * u, 2]), E([0.1 / u]), **checked(125.0 * u)),
            ]
        )

    x = np.array([10.0, 500.0, 2100.0])
    right = pair(1.0).first_failure_sf(x)
    assert pair(unit).first_failure_sf(x * unit) == pytest.approx(
        right, rel=1e-8
    )


def test_dates_that_never_repeat_together():
    pair = beside(
        [
            spec(E([0.001]), E([0.1]), **checked(100.0)),
            spec(E([0.001]), E([0.1]), **checked(100.0 * math.sqrt(2))),
        ]
    )
    x = np.array([90.0, 1000.0])
    given = pair.first_failure_sf(x)
    drawn = pair.first_failure_sf(
        x, method="simulate", mc_samples=4000, seed=1
    )
    assert given == pytest.approx(drawn, abs=0.03)
    with pytest.raises(NotImplementedError, match="do not repeat together"):
        pair.mean_time_to_first_failure()


def test_the_mean_once_some_dates_have_ended():
    # One replaced at given times beside one that is tested for good, and
    # before one replaced at given times that fails the system alone.
    ends = {"preventive": {"replace_at": [300.0, 700.0]}}
    pair = beside(
        [
            spec(E([0.002]), E([0.05]), **ends),
            spec(E([0.001]), E([0.05]), **checked(100.0)),
        ]
    )
    plain = beside(
        [
            spec(E([0.002]), E([0.05])),
            spec(E([0.001]), E([0.05]), **checked(100.0)),
        ]
    )
    # (Of units that do not wear, replacing one changes nothing.)
    assert pair.mean_time_to_first_failure() == pytest.approx(
        plain.mean_time_to_first_failure(), rel=1e-9
    )
    line = in_a_row([spec(E([0.002]), **ends), spec(E([0.001]), **ends)])
    assert line.mean_time_to_first_failure() == pytest.approx(
        1.0 / 0.003, rel=1e-5
    )


def test_units_that_never_fail_make_the_mean_infinite():
    unit = spec(W([1000, 2.5], lfp_p=0.7), E([0.05]), **checked(200.0))
    assert beside([unit, unit]).mean_time_to_first_failure() == math.inf
    # (Mended at once, one is never down as the other fails.)
    unit = spec(WEARS, **block(200.0))
    assert beside([unit, unit]).mean_time_to_first_failure() == math.inf


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_unit_of_time_changes_the_answer(unit):
    """Three wearing units tested together, struck by shocks, any of which
    fails the system; a short-lived unit beside one that lasts; and a unit
    replaced on dates in series with one that outlasts it by far. The states
    that stand for a life once grew with the root of the unit of time, and
    rounding with them."""

    def systems(u):
        worn = spec(W([1.5e5 * u, 3.2]), E([0.036 / u]), **checked(250.0 * u))
        yield beside(
            [worn] * 3, 3, ccf_groups=[CCFGroup([*"abc"], Shocks(1e-4 / u))]
        )
        yield beside(
            [
                spec(W([400.0 * u, 2.0]), E([0.05 / u]), **checked(100.0 * u)),
                spec(E([1e-4 / u]), E([0.05 / u])),
            ]
        )
        yield in_a_row(
            [
                spec(W([500.0 * u, 2.0]), **block(100.0 * u)),
                spec(W([9e6 * u, 3.0])),
            ]
        )

    times = np.array([200.0, 4000.0])
    for one, other in zip(systems(1.0), systems(unit)):
        given = other.mean_time_to_first_failure() / unit
        right = one.mean_time_to_first_failure()
        assert given == pytest.approx(right, rel=1e-6)
        given = other.first_failure_sf(times * unit)
        assert apart(given, one.first_failure_sf(times)) < 1e-6


@pytest.mark.parametrize("sure", [0.0, 300.0, 1027.0, 1e5])
@pytest.mark.parametrize("beside_it", [False, True], ids=["alone", "beside"])
def test_the_last_of_the_given_replacements_has_a_life_of_its_own(
    sure, beside_it
):
    """Replaced at 100 and 250 and no more: with a guaranteed life the one
    put in at 250 lasts that long and then its own, however many times 250
    that is. Beside one that is always up again at once, for ever."""
    late = spec(W([1000.0, 2.0], gamma=sure), **by_dates([100.0, 250.0]))
    if beside_it:
        rbd = beside([late, spec(E([0.01]))])
        assert rbd.mean_time_to_first_failure() == math.inf
        return

    def lasts(age):
        return np.exp(-((np.maximum(age - sure, 0.0) / 1000.0) ** 2))

    first = quad(lasts, 0.0, 100.0)[0] if sure < 100.0 else 100.0
    then = quad(lasts, 0.0, 150.0)[0] if sure < 150.0 else 150.0
    whole = sure + 1000.0 * math.gamma(1.5)
    right = first + lasts(100.0) * (then + lasts(150.0) * whole)
    rbd = in_a_row([late])
    assert rbd.mean_time_to_first_failure() == pytest.approx(right, rel=1e-6)


def test_a_unit_replaced_on_dates_beside_one_that_outlasts_it():
    """In series: the mean is the sum over the dates of what the first is up
    in each, given that both have lasted to it."""
    every, scale, last = 100.0, 500.0, 9e6
    rbd = in_a_row([spec(W([scale, 2.0]), **block(every)), spec(W([last, 3]))])
    points, weights = np.polynomial.legendre.leggauss(8)
    t = np.arange(20000)[:, None] * every + (points + 1.0) * every / 2.0
    lasts = np.exp(
        -np.floor(t / every) * (every / scale) ** 2
        - (np.mod(t, every) / scale) ** 2
        - (t / last) ** 3
    )
    right = (lasts * weights).sum() * every / 2.0
    assert rbd.mean_time_to_first_failure() == pytest.approx(right, rel=1e-6)


@pytest.mark.parametrize("off", [0.0, 5.0], ids=["in no time", "off line"])
def test_a_shock_that_strikes_a_unit_the_system_does_not_need(off):
    """The system is up while ``a`` is, whatever ``b`` does: ``a`` lasts from
    one replacement to the next if neither its life nor a shock ends first,
    and no shock strikes it while it is off line."""
    long, rate = 250.0, 4e-3
    more = {"duration": FIXED([off])} if off else {}
    unit = spec(W([300.0, 2.0]), W([20.0, 1.5]), **by_age(long, **more))
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t"), ("a", "j"), ("j", "t")],
        {"a": unit, "b": unit, "j": PerfectReliability},
        ccf_groups=[CCFGroup(["a", "b"], Shocks(rate, 0.6, 1e-3))],
    )
    rate = 0.6 * rate + 1e-3

    def lasts(t):
        each = np.floor(t / (long + off))
        ran = np.minimum(t - each * (long + off), long)
        whole = (long / 300.0) ** 2 + rate * long
        return np.exp(-each * whole - (ran / 300.0) ** 2 - rate * ran)

    times = np.array([40.0, 252.0, 400.0, 1300.0])
    assert rbd.analysis_routes()["first_failure_sf"].route == "numerical"
    assert apart(rbd.first_failure_sf(times), lasts(times)) < RTOL
    of_one = quad(lasts, 0.0, long)[0] + off * lasts(long)
    mean = of_one / (1.0 - lasts(long))
    assert rbd.mean_time_to_first_failure() == pytest.approx(mean, rel=RTOL)


@pytest.mark.parametrize(
    "shape, mend",
    [(4.0, LN([math.log(1e-7), 0.5])), (2.5, E([1e2])), (4.0, E([1e3]))],
)
def test_a_pair_that_seldom_fails_does_not_last_for_ever(shape, mend):
    # Two units that wear, both replaced twice at first: their mean time to
    # failing together is next to one over how often they do in the long run
    # without that, or it is refused. (The first pair's was given as infinite.)
    life = W([8000.0, shape])
    pair = beside([spec(life, mend, **by_dates([10.0, 20.0]))] * 2)
    often = beside([spec(life, mend)] * 2).system_failure_frequency()
    try:
        mean = pair.mean_time_to_first_failure()
    except NotSettled:
        assert often < 1e-12
    else:
        assert mean == pytest.approx(1.0 / often, rel=RTOL)


def test_a_chain_too_large_is_refused(monkeypatch):
    rbd = SYSTEMS["each its own, two of three"]()
    monkeypatch.setattr(_joint_stages, "MOST_STATES", 100)
    with pytest.raises(NotImplementedError, match="more than the 100 states"):
        rbd.first_failure_sf(100.0)
    route = rbd.analysis_routes()["first_failure_sf"]
    assert route.route == "refused" and "simulate" in route.reason


def test_what_is_still_refused():
    wears = spec(WEARS, MENDED, **by_age(600.0))
    for rbd, why in (
        (
            beside([wears, wears], repair_crews=1),
            "repairs that wait for a crew",
        ),
        (
            beside(
                [
                    spec(
                        WEARS,
                        MENDED,
                        preventive={
                            "interval": 100.0,
                            "policy": "condition",
                            "threshold": 0.1,
                        },
                    )
                ]
                * 2
            ),
            "on condition",
        ),
        (
            beside(
                [spec(WEARS, MENDED, **checked(50.0, duration=FIXED([60.0])))]
                * 2
            ),
            "as long as the time between",
        ),
    ):
        with pytest.raises(NotImplementedError, match=why):
            rbd.first_failure_sf(100.0)
        assert rbd.analysis_routes()["first_failure_sf"].route == "refused"
    with pytest.raises(NotImplementedError, match="has been moved"):
        beside([wears, wears]).first_failure_sf(
            100.0, state={"a": NodeState(age=10.0, due_in=20.0)}
        )


# -- the mean of parts that each fail the system ------------------------------


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize(
    "life",
    [
        dict(params=[588.0, 2.7]),
        dict(params=[588.0, 0.8]),
        dict(params=[500.0, 2.0], gamma=300.0),
        dict(params=[588.0, 2.7], f0=0.1),
    ],
    ids=["wears", "infant", "guaranteed", "some dead"],
)
def test_the_mean_of_a_unit_tested_in_no_time_is_its_life_s(life, unit):
    # Whatever its tests do, it first fails as its first life ends.
    given = dict(life, params=[life["params"][0] * unit, life["params"][1]])
    if "gamma" in given:
        given["gamma"] *= unit
    model = surv.Weibull.from_params(**given)
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": model,
                "repairability": surv.Exponential.from_params([0.05 / unit]),
                "inspection": {"interval": 350.0 * unit, "offset": 90 * unit},
            }
        },
    )
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        float(model.mean()), rel=1e-6
    )


def test_the_mean_beside_a_part_that_nothing_replaces():
    # One replaced every 100, one that lasts 3,000 at the least: next to none
    # of the second fail in the first cycles, and it is not taken for one that
    # never does. By quadrature, a cycle at a time.
    short = surv.Weibull.from_params([1000.0, 3.0])
    long = surv.Weibull.from_params([2000.0, 4.0], gamma=3000.0)
    mended = surv.Exponential.from_params([0.1])
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": {
                "reliability": short,
                "repairability": mended,
                "preventive": {"interval": 100.0, "policy": "block"},
            },
            "b": {"reliability": long, "repairability": mended},
        },
    )
    x = (np.arange(10_000 * 20) + 0.5) / 20.0
    kept = short.sf(100.0) ** np.floor(x / 100.0) * short.sf(x % 100.0)
    right = float(np.sum(kept * long.sf(x))) / 20.0
    assert rbd.mean_time_to_first_failure() == pytest.approx(right, rel=1e-4)


def test_a_tiny_chance_of_lasting_keeps_its_digits():
    # A part that fails the system by itself, long after most have: by its own
    # survival function, and not by one less the chance that it has failed,
    # which goes in steps there.
    life = W([4000.0, 1.7])
    rbd = beside([spec(life, E([0.05]), **checked(500.0))])
    x = np.array([2.0e4, 2.8e4, 3.4e4])
    right = np.exp(-((x / 4000.0) ** 1.7))
    assert right.max() < 1e-6 and right.min() < 1e-16
    np.testing.assert_allclose(rbd.first_failure_sf(x), right, rtol=1e-12)


def test_the_mean_of_a_wearing_part_beside_a_group_is_quick():
    # Its chance of lasting went in steps far out, which an integral halved
    # its pieces for, for minutes.
    rbd = RepairableRBD(
        [("s", "g"), ("g", "v"), ("v", "t")],
        {
            "g": spec(W([8000.0, 2.5]), LN([math.log(120.0), 0.7]))
            | {
                "standby": {
                    "units": 2,
                    "dormancy_factor": 0.2,
                    "switching_probability": 0.95,
                }
            },
            "v": spec(W([4000.0, 1.7]), E([0.02])),
        },
    )
    mean = rbd.mean_time_to_first_failure()
    x = np.linspace(0.0, 4.0e4, 1201)
    lasts = rbd.first_failure_sf(x)
    assert mean == pytest.approx(np.trapezoid(lasts, x), rel=1e-3)
    assert lasts[-1] < 1e-12


@pytest.mark.parametrize("other", ["tested", "on dates", "nothing"])
def test_a_unit_in_its_guaranteed_life_keeps_a_system_up(other):
    """It cannot have failed yet, whatever the unit beside it does: asked
    for a time within the guaranteed life, the search for the end of a life
    that had not begun to fail never ended."""
    more = {
        "tested": checked(730.0),
        "on dates": by_dates([8760.0, 21900.0]),
        "nothing": {},
    }[other]
    sure = spec(
        W([297.0, 2.0], gamma=247.7), E([0.04]), **by_dates([250.0, 625.0])
    )
    rbd = beside([spec(W([121.0, 1.9]), E([0.07]), **more), sure])
    x = [1.0, 50.0, 90.0, 99.0, 110.0, 200.0, 247.0]
    np.testing.assert_array_equal(rbd.first_failure_sf(x), 1.0)
    assert rbd.first_failure_sf(1000.0) < 1.0


def test_a_unit_in_its_guaranteed_life_may_be_down_for_its_replacement():
    """The system fails if the unit beside it does then: at 1 in 50 an
    hour, over the 4 hours after each 100."""
    task = {"preventive": {"interval": 100.0, "duration": FIXED([4.0])}}
    sure = spec(W([297.0, 2.0], gamma=1e4), E([0.04]), **task)
    rbd = beside([sure, spec(E([0.02]))])
    right = np.exp(-0.02 * np.array([0.0, 2.0, 4.0, 5.0, 8.0]))
    x = [99.0, 102.0, 150.0, 205.0, 300.0]
    np.testing.assert_allclose(rbd.first_failure_sf(x), right, rtol=1e-6)
