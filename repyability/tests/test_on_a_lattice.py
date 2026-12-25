"""Units replaced at an age whose replacement is put off, some of them dead on
arrival or guaranteed for a time, or that are upgraded: cases that were far
off, against the units put in at each step of a lattice
(``accuracy.on_a_lattice``); and the lattice against closed forms."""

from dataclasses import replace

import numpy as np
import pytest
import surpyval as surv
from scipy import stats

from repyability import NodeState, RepairableRBD
from repyability.tests.accuracy import load
from repyability.tests.accuracy.lives import Life, exponential, weibull
from repyability.tests.accuracy.on_a_lattice import (
    Exact,
    Kept,
    OnDates,
    Time,
    compared,
)

EIGHT = Time(life=exponential(8.0))


@pytest.mark.parametrize("dead", [0.0, 0.2])
def test_the_lattice_of_exponential_times(dead):
    """Never replaced: a chain of two states. Of those put in, a share is dead
    on arrival, so a repair ends as often as one puts in a live one."""
    unit = Kept(exponential(300.0, dead=dead), 5000.0, EIGHT, Time())
    t = np.array([1.0, 5, 50, 200, 800])
    fails, back = 1 / 300, (1 - dead) / 8
    long_run = fails / (fails + back)
    fades = np.exp(-(fails + back) * t)
    down, settled = unit.values(t, 1.0)["down"]
    assert settled.all()
    right = long_run + (dead - long_run) * fades
    np.testing.assert_allclose(down, right, rtol=1e-6)


def test_the_lattice_of_a_unit_that_never_fails():
    """A guaranteed life, replaced every 100 h for 8 h."""
    unit = Kept(weibull(1.0, 2.0, offset=1e6), 100.0, EIGHT, Time(8.0))
    t = np.array([99.0, 100, 107, 108, 207, 208, 216, 324])
    values = unit.values(t, 1.0)
    np.testing.assert_allclose(
        values["down"][0], [0, 1, 1, 0, 0, 1, 0, 0], atol=1e-9
    )
    np.testing.assert_allclose(
        values["preventive"][0], [0, 0, 1, 1, 1, 1, 2, 3], atol=1e-9
    )


#: A unit of a mean life of about 900 h, replaced at 200 h.
UNIT = Kept(weibull(1000.0, 2.0), 200.0, EIGHT, Time(4.0))
WORN = weibull(300.0, 6.0)

CASES = {
    # Those put in once the first has failed come to their age on time,
    # however late its own replacement is put off to ...
    "put off": replace(UNIT, start=("up", 10.0, 380.0)),
    "put off for long": replace(UNIT, start=("up", 10.0, 800.0)),
    "put off, in no time": replace(
        UNIT, start=("up", 10.0, 800.0), takes=Time()
    ),
    # ... and however sure it is to fail before (these were never replaced).
    "put off past its life": replace(
        UNIT, life=WORN, start=("up", 190.0, 900.0)
    ),
    "put off past its life, some dead": replace(
        UNIT, life=replace(WORN, dead=1e-4), start=("up", 190.0, 900.0)
    ),
    # Those dead on arrival at 0 were not counted.
    "guaranteed, some dead, repaired in no time": replace(
        UNIT,
        life=weibull(800.0, 2.0, offset=150.0, dead=0.1),
        repair=Time(),
    ),
    # A repair and an age that are both on the grid's points.
    "a fixed repair, soon due": replace(
        UNIT, repair=Time(1.75), start=("up", 162.0, 38.0)
    ),
}


@pytest.mark.parametrize("unit", CASES.values(), ids=CASES)
def test_a_replacement_put_off(unit):
    t = np.array([1.75, 30, 180, 203, 230, 399, 410, 640, 790, 830, 1000])
    for answer in compared(unit, t, 0.25):
        assert not answer.check().missed, answer.check()


def test_the_replacements_of_a_unit_put_off_past_its_life():
    """By hand: a unit 200 h old that all but surely fails by 400 h, though
    its replacement is put off to 900 h; those after it hardly ever fail, and
    are replaced each 200 h: more than three by 1,100 h."""
    unit = replace(UNIT, life=weibull(300.0, 12.0), start=("up", 200.0, 900.0))
    state = unit.state
    assert state is not None
    events = unit.diagram().expected_events(1100.0, state=state)
    assert events.node_preventive["a"] > 3.0


LOGNORMAL = Time(life=Life(((1.0, "lognormal", 0.2, 0.45),)))
LATE = {
    # One in a million is dead on arrival: how long until a live one is in is
    # all but how long the first takes.
    "few dead, put in late": replace(
        UNIT,
        life=weibull(1000.0, 6.0, dead=1e-6),
        at=149.0,
        repair=LOGNORMAL,
        takes=Time(),
        start=("repair", 0.0),
    ),
    # What follows a replacement of varying length rises and falls.
    "some dead, replaced in a varying time": replace(
        UNIT,
        life=weibull(1000.0, 1.757, offset=162.0, dead=0.02),
        at=1141.0,
        repair=Time(life=exponential(4.0)),
        takes=Time(life=exponential(23.0)),
        start=("up", 263.0, 878.0),
    ),
    # Repairs one after another of a time that is a whole number of times
    # in what is asked for: the next is in at those times.
    "a third dead, in fixed repairs": replace(
        UNIT,
        life=weibull(1000.0, 3.0, dead=1 / 3),
        repair=Time(50.0),
        start=("replacement", 0.0),
    ),
}


@pytest.mark.parametrize("end", [50.0, 5000.0])
@pytest.mark.parametrize("policy", [None, "age"])
def test_dead_ones_whose_repairs_outlast_the_window(policy, end):
    """Units that all but never fail within 50 h: those down are the dead ones,
    in one repair after another, of a gamma time that may take years."""
    dead, shape, scale = 0.1, 1 / 9, 10800.0
    unit = {
        "reliability": surv.Weibull.from_params([1000.0, 12.0], f0=dead),
        "repairability": surv.Gamma.from_params([shape, 1 / scale]),
    }
    if policy:
        unit["preventive"] = {"policy": policy, "interval": 400.0}
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    t = np.array([1.0, 5.0, 50.0])
    n = np.arange(1, 17)[:, None]
    waits = stats.gamma.sf(t, n * shape, scale=scale)
    right = (1 - dead) * np.sum(dead**n * waits, axis=0)
    found = rbd.point_unavailability(np.append(t, end))[:3]
    np.testing.assert_allclose(found, right, rtol=1e-4)


@pytest.mark.parametrize("unit", LATE.values(), ids=LATE)
def test_units_put_in_late(unit):
    at = np.array([unit.at, 2 * unit.at])
    soon = np.add.outer(at, [0.5, 1.375, 2, 4, 50, 54, 104, 204]).ravel()
    t = np.append(soon, [4, 54, 104, 154, 2700, 2800, 2850])
    t = np.unique(t[t < 2.6 * unit.at])
    for answer in compared(unit, t, 0.125):
        assert not answer.check().missed, answer.check()


#: Units guaranteed for 60 h, replaced at 400 h in a time that varies.
SURE = Kept(
    weibull(1000.0, 0.7, offset=60.0),
    400.0,
    repair=Time(life=exponential(0.2)),
    takes=Time(life=exponential(5.0)),
)
SURE_AT_FIRST = {
    "back in minutes": SURE,
    "back in hours": replace(SURE, repair=Time(life=exponential(4.0))),
    "replaced in days": replace(SURE, takes=Time(life=exponential(60.0))),
    "wearing": replace(SURE, life=weibull(1000.0, 1.5, offset=60.0)),
    "some dead": replace(
        SURE, life=weibull(1000.0, 0.7, offset=60.0, dead=0.02)
    ),
}


@pytest.mark.parametrize("later", [[], [3000.0]], ids=["alone", "and later"])
@pytest.mark.parametrize("unit", SURE_AT_FIRST.values(), ids=SURE_AT_FIRST)
def test_as_those_a_replacement_put_in_can_first_fail(unit, later):
    """They were put in at any time from 400 h on, so more and more of them
    can fail from 460 h, and a repair that takes minutes is followed from
    then: as closely if a time long after is asked for too."""
    t = 460.0 + np.array([0.125, 0.25, 0.5, 1.0, 3.0])
    down, settled = unit.values(t, 1 / 32)["down"]
    assert settled.sum() > 3
    found = unit.diagram().point_unavailability(np.append(t, later))[:5]
    np.testing.assert_allclose(found[settled], down[settled], rtol=1e-4)


UPGRADED = replace(UNIT, upgrade=(338.0, weibull(1500.0, 3.8)))
BACK = {
    "at any time": UPGRADED,
    "as its first replacement ends": replace(
        UPGRADED, upgrade=(204.0, UPGRADED.life)
    ),
    "as the repair it is in ends": replace(
        UPGRADED,
        repair=Time(100.0),
        start=("repair", 40.0),
        upgrade=(60.0, UPGRADED.life),
    ),
    "as the replacement it is in ends": replace(
        UPGRADED,
        takes=Time(30.0),
        start=("replacement", 10.0),
        upgrade=(20.0, UPGRADED.life),
    ),
    "soon after a repair of a known time": replace(
        UPGRADED,
        life=weibull(1000.0, 3.0, dead=0.4),
        repair=Time(6.0),
        takes=Time(6.0),
    ),
}


@pytest.mark.parametrize("unit", BACK.values(), ids=BACK)
def test_the_instants_after_an_upgrade(unit):
    """The unit up is replaced, and is back, and comes to its age, and is
    back from that, at times that are known. One back at the instant of the
    upgrade itself was down as it fell due, and is not replaced again."""
    when, takes = unit.upgrade[0], unit.takes.fixed
    t = np.cumsum([when, takes, unit.at, takes, unit.at])
    t = np.unique(np.concatenate([t, t + 1.0, t - 1.0]))
    for answer in compared(unit, t[t > 0], 0.5):
        assert not answer.check().missed, answer.check()


KEPT = replace(UPGRADED, swapped=False)
STAYS = {
    "replaced in a fixed time": KEPT,
    "replaced in no time, some dead": replace(
        KEPT,
        life=weibull(1000.0, 3.0, dead=0.4),
        repair=Time(life=weibull(15.0, 2.0)),
        takes=Time(),
    ),
    "in its replacement at the upgrade": replace(
        KEPT,
        takes=Time(life=exponential(10.0)),
        upgrade=(209.0, weibull(300.0, 1.5, dead=0.02)),
    ),
    "in a repair at first": replace(
        KEPT,
        life=weibull(600.0, 2.0),
        repair=Time(10.0),
        takes=Time(3.0),
        start=("repair", 4.0),
        upgrade=(500.0, weibull(150.0, 2.0)),
    ),
    "in its replacement at first": replace(
        KEPT,
        takes=Time(20.0),
        start=("replacement", 5.0),
        upgrade=(8.0, weibull(300.0, 2.0)),
    ),
    # The few that are still in the repair of one dead on arrival are what
    # is down.
    "guaranteed, some dead": replace(
        KEPT, life=weibull(1000.0, 4.0, offset=180.0, dead=0.4)
    ),
    # None is put in between those that follow the dead ones and those due.
    # (This raised a TypeError.)
    "guaranteed past its age, some dead": replace(
        KEPT,
        life=weibull(1000.0, 3.0, offset=350.0, dead=0.4),
        repair=Time(life=weibull(4.0, 1.5)),
        takes=Time(),
    ),
}


@pytest.mark.parametrize("unit", STAYS.values(), ids=STAYS)
def test_a_unit_kept_in_service_at_an_upgrade(unit):
    """The unit up stays until it fails or comes to its age, and those put in
    from then on have the new life: soon after the upgrade, and as a unit that
    does not fail comes to its age, is back, and comes to it again."""
    takes = unit.takes.fixed if unit.takes.life is None else 10.0
    first = {"up": 0.0, "repair": 6.0, "replacement": 15.0}
    turns = np.arange(1, 4) * (unit.at + takes)
    ages = turns - takes + first[unit.start[0] if unit.start else "up"]
    at = np.concatenate([[unit.upgrade[0]], ages, ages + takes])
    t = np.unique(np.add.outer(at, [-1.0, 0.0, 0.5, 2.0, 11.0]))
    t = t[(t >= unit.upgrade[0]) & (t < at[0] + 2.2 * unit.at)]
    for answer in compared(unit, t, 0.5):
        assert not answer.check().missed, answer.check()


VARIES = Time(life=weibull(3.0, 2.0))
#: An ordinary unit kept in service through an upgrade to a life 20 times
#: better, whose replacements take no time, or one that varies.
FAR_BETTER = {
    takes: replace(
        KEPT,
        life=weibull(1500.0, 2.4),
        at=399.0,
        repair=Time(life=weibull(4.0, 1.3)),
        takes=time,
        upgrade=(499.0, weibull(30000.0, 2.4)),
    )
    for takes, time in (("no time", Time()), ("varies", VARIES))
}


@pytest.mark.parametrize("unit", FAR_BETTER.values(), ids=FAR_BETTER)
def test_a_unit_kept_in_service_until_a_far_better_one_is_put_in(unit):
    """As the last of the old kind come to their age, and once they are out,
    few are down: what the old kind alone would do, and does not, is no part
    of it."""
    t = [600.0, 797.0, 799.0, 803.0, 812.0, 897.0, 899.0, 901.0, 904.0, 1000.0]
    for answer in compared(unit, np.array(t), 0.5):
        assert not answer.check().missed, answer.check()


def just_after(unit, times, what: str, first: int):
    """How fast a value on the lattice changes just after each time: the slope
    there of a polynomial through seven, an eighth of an hour apart, from the
    ``first`` (0, or 1 where what happens at that very time is not in it)."""
    step = 0.125
    k = np.arange(first, first + 7.0)
    slope = np.linalg.solve(np.vander(k, increasing=True).T, np.eye(7)[1])
    t = np.add.outer(times, step * k)
    coarse, fine = (
        unit.values(t.ravel(), h)[what][0] for h in (0.125, 0.0625)
    )
    value = fine + (fine - coarse) / 3
    return value.reshape(t.shape) @ slope / step


TURNS = {
    "in 3 h": (Time(3.0), [499.0, 801.0, 805.0, 901.0, 902.0, 905.0]),
    "varies": (VARIES, [499.0, 802.0, 806.0, 898.0, 902.0]),
}


@pytest.mark.parametrize("takes, times", TURNS.values(), ids=TURNS)
def test_how_fast_a_unit_kept_in_service_changes_at_its_dates(takes, times):
    """At the very instants at which some come to their age, are back, or are
    repaired who were dead on arrival; whatever other times are asked for."""
    unit = replace(
        KEPT,
        life=weibull(1500.0, 2.0, dead=0.02),
        at=399.0,
        repair=Time(4.0),
        takes=takes,
        upgrade=(499.0, weibull(3000.0, 2.0, dead=0.02)),
    )
    rbd = unit.diagram()
    fails = just_after(unit, times, "failures", 1)
    np.testing.assert_allclose(rbd.failure_frequency(times), fails, 1e-4)
    back_less_down = -just_after(unit, times, "down", 0)
    rate = rbd.availability_rate(times).rate
    turnover = 2 * fails + np.abs(back_less_down)
    np.testing.assert_array_less(np.abs(rate - back_less_down), turnover / 5e3)
    alone = rbd.availability_rate(times[2]).rate
    assert alone == pytest.approx(rate[2], rel=1e-6)


def test_an_upgrade_once_no_unit_put_in_before_it_is_left():
    """Units of which four in ten are dead on arrival, upgraded at 807 h to a
    far better life. The last of the old life is out by 1,506 h, so few are
    down from then on, and those are of the new life alone: what the old would
    do, with and without it, is as large and no longer counts."""
    unit = replace(
        KEPT,
        life=weibull(1000.0, 3.14, dead=0.4),
        at=699.0,
        repair=Time(life=weibull(4.0, 3.53)),
        takes=Time(),
        upgrade=(807.0, weibull(1500.0, 3.75)),
    )
    t = np.array([1669.0, 1785.0, 1832.0, 2134.0])
    for answer in compared(unit, t, 1.0):
        assert not answer.check().missed, answer.check()


def test_a_unit_kept_in_service_that_cannot_fail_yet():
    """By hand: with an age of 200 h and a guarantee of 300 h, it is down in
    its replacements alone. The third is under way at a time past 600 h if two
    of the exponential times that they take are over by then, and not three.
    (At 600 h, where none is, the chance was given as 0.0005.)"""
    unit = replace(
        KEPT,
        life=weibull(1000.0, 2.0, offset=300.0),
        takes=Time(life=exponential(3.0)),
        upgrade=(500.0, weibull(500.0, 2.0)),
    )
    t = np.array([500.0, 590.0, 600.0, 600.5, 601.0])
    down = unit.diagram().point_unavailability(t)
    s = np.maximum(t - 600.0, 0.0) / 3.0
    np.testing.assert_allclose(down[:3], 0.0, atol=1e-12)
    # (The units of the new life, in for an hour at most, may have failed.)
    np.testing.assert_allclose(down, 0.5 * s**2 * np.exp(-s), atol=4e-6)


def test_a_repair_at_first_of_two_kinds():
    """Nearly all of a few hours, and a few of some days: the units put in
    after one come to their age as closely followed after the few as after the
    many (0.0006 of the chance was missing as the second replacement is due).
    """
    kinds = Life(((0.98, "weibull", 4.0, 3.0), (0.02, "weibull", 100.0, 1.0)))
    unit = replace(
        UNIT, repair=Time(life=kinds), takes=Time(), start=("repair", 0.0)
    )
    t = np.array([199.0, 210.0, 215.0, 250.0, 410.0, 420.0, 440.0])
    right, settled = unit.values(t, 0.5)["down"]
    assert settled.all()
    down = unit.diagram().point_unavailability(t, state=unit.state)
    np.testing.assert_allclose(down, right, rtol=5e-5)


@pytest.mark.parametrize(
    "name, seed",
    [
        ("with_a_replacement_moved", 150006),
        ("kept_through_an_upgrade", 150001),
    ],
)
def test_units_in_after_all_but_a_known_time(name, seed):
    """Some dead on arrival, so that the sum of the replacements' times and
    those until a live one is in all but jumps, from one number to its
    neighbour: what is between them was halved for ever."""
    pytest.importorskip("mpmath")  # (load() needs it)
    for answer in load()[f"on_a_lattice.{name}"].answers(seed):
        assert not answer.check().missed, answer.result


def test_units_repaired_for_many_ages():
    """The times of many replacements and repairs together spread past what
    is asked about: the rest of them is not forgotten."""
    unit = replace(
        UNIT,
        life=weibull(960.0, 2.0, offset=144.0, dead=0.1),
        at=96.0,
        repair=Time(life=weibull(470.0, 2.9)),
        takes=Time(life=weibull(60.0, 3.8)),
        start=("up", 48.0, 16.0),
    )
    t = np.array([700.0, 1500, 2100, 2336, 2340])
    for answer in compared(unit, t, 4.0):
        assert not answer.check().missed, answer.check()


def test_an_upgrade_after_the_repair_a_unit_starts_in():
    """The unit in service at the upgrade is kept. One 40 h into a repair of
    100 h is new, of the old life, at 60 h; upgraded at 180 h, or at 50 h, to
    a life that is ten times as long, it keeps the old one, or has the new."""
    old, new = weibull(100.0, 3.0), weibull(1000.0, 3.0)
    unit = replace(
        UNIT, life=old, at=400.0, repair=Time(100.0), start=("repair", 40.0)
    )
    t = np.array([70.0, 100, 130, 155])
    for when, life in ((180.0, old), (50.0, new)):
        spec = {
            "reliability": old.model(),
            "repairability": unit.repair.model(),
            "preventive": {"interval": 400.0, "duration": unit.takes.model()},
            "upgrade": {
                "at": when,
                "reliability": new.model(),
                "replace_in_service": False,
            },
        }
        rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
        down = rbd.point_unavailability(np.append(t, 1000.0), state=unit.state)
        np.testing.assert_allclose(down[:-1], life.failed(t - 60.0), rtol=1e-3)


def in_turn(n: int, x: np.ndarray, mean: float) -> np.ndarray:
    """The chance that ``n`` repairs of exponential times are over by ``x``."""
    if n == 0:
        return np.where(x >= 0.0, 1.0, 0.0)
    return stats.gamma.cdf(x, n, scale=mean)


@pytest.mark.parametrize("late", [False, True])
def test_a_life_that_is_known(late):
    """A life of 1,000 h exactly, repaired in 8 h on average, new or down at
    first: the n-th failure comes as long after n lives as the repairs before
    it took together, however many there were."""
    spec = {
        "reliability": Exact(1000.0).model(),
        "repairability": EIGHT.model(),
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    state = {"a": NodeState(alive=False)} if late else None
    lives = np.array([1.0, 2, 3, 6])
    t = np.add.outer(1000.0 * lives, [-1.0, 0, 0.5, 2, 5, 20, 60]).ravel()
    down = np.exp(-t / 8.0) * late
    failed = np.zeros(len(t))
    for n in range(1, 8):
        since, before = t - 1000.0 * n, n - 1 + late
        begun = in_turn(before, since, 8.0)
        down += begun - in_turn(before + 1, since, 8.0)
        failed += np.where(since > 0.0, begun, 0.0)
    given = rbd.point_unavailability(t, state=state)
    np.testing.assert_allclose(given, down, rtol=1e-6, atol=1e-15)
    events = rbd.expected_events(t, state=state)
    np.testing.assert_allclose(events.node_failures["a"], failed, rtol=1e-6)
    assert not np.any(events.node_preventive["a"])
    unplanned = events.node_unplanned_downtime
    assert unplanned is not None
    np.testing.assert_allclose(unplanned["a"], events.node_downtime["a"])


def test_a_life_that_is_known_from_an_age():
    """By hand: a unit 150 h old of a life of 400 h fails at 250 h, and each
    after it 400 h after a repair of 8 h on average: seven in all by 3,000 h,
    and all but surely repaired, which take 56 h on average."""
    unit = Kept(
        Exact(400.0), np.inf, EIGHT, Time(), start=("up", 150.0, np.inf)
    )
    events = unit.diagram().expected_events(3000.0, state=unit.state)
    assert events.node_failures["a"] == pytest.approx(7.0, rel=1e-9)
    assert events.node_downtime["a"] == pytest.approx(56.0, rel=1e-8)


@pytest.mark.parametrize(
    "dead, new", [(0.0, False), (0.3, True), (0.3, False)]
)
def test_a_guaranteed_life_put_in_late(dead, new):
    """1,000 h guaranteed, then a Weibull life: down at first, or a share dead
    on arrival. A live one is in after an exponential time (each repair is the
    last with the chance that the next is live), and is down after its first
    failure for as long again."""
    rate, known = 0.1 * (1.0 - dead), 1000.0
    x, w = np.polynomial.legendre.leggauss(60)

    def summed(function, until):
        at = until * (1.0 + x) / 2.0
        return sum(until / 2.0 * w * [function(one) for one in at])

    def since(y):
        def failing(age):
            dense = 2.0 * age / 1e6 * np.exp(-((age / 1e3) ** 2))
            return dense * np.exp(-rate * (y - age))

        return summed(failing, y)

    soon = np.array([0.5, 2.0, 5.0, 20.0])
    right = []
    for y in soon:
        later = summed(lambda v: rate * np.exp(-rate * v) * since(y - v), y)
        waits = dead if new else 1.0
        still = waits * np.exp(-rate * (known + y))
        right.append(still + (1.0 - waits) * since(y) + waits * later)
    life = weibull(1000.0, 2.0, offset=known, dead=dead)
    repair = Time(life=exponential(10.0))
    start = None if new else ("repair", 0.0)
    unit = Kept(life, np.inf, repair, Time(), start)
    given = unit.diagram().point_unavailability(known + soon, state=unit.state)
    np.testing.assert_allclose(given, right, rtol=1e-4)


@pytest.mark.parametrize("takes", [Time(), Time(8.0), EIGHT])
def test_the_lattice_of_units_replaced_on_dates(takes):
    """An exponential life, 0.2 of them dead on arrival, repaired in no time
    and replaced every 100 h: it fails at a constant rate while up, and each
    put in comes after 0.25 dead ones on average. Up again, but for one in
    e^12.5, by the next date."""
    unit = OnDates(exponential(500.0, dead=0.2), 100.0, takes)
    t = np.array([50.0, 100, 101, 108, 109, 150, 200, 201, 250])
    k, since = np.floor(t / 100), t % 100
    down = np.exp(-since / 8) if takes == EIGHT else (since < takes.fixed)
    until = 8 * (1 - down) if takes == EIGHT else np.minimum(since, 8.0)
    # Down after a date, down by then, and replaced before.
    out = (down * (k > 0)).astype(float)
    lasted = (until + 8.0 * (k - 1)) * (k > 0) * (takes != Time())
    done = np.where(since > 0, k, k - 1) * (k > 0)
    fails = (t - lasted) / 500
    # (What is over at a time, or begins, is not before it.)
    waits = out * (since > 0) + (takes == Time(8.0)) * (since == 8)
    dead = 0.25 * (1 + fails + done - waits)
    values = unit.values(t, 1.0)
    for name, right in (
        ("down", out),
        ("downtime", lasted),
        ("failures", fails + dead),
        ("preventive", done),
    ):
        found, settled = values[name]
        assert (settled | (right < 1e-6)).all()
        np.testing.assert_allclose(found, right, rtol=1e-5, atol=1e-8)


SOME_DEAD = weibull(1000.0, 2.0, dead=0.2)
ON_DATES = {
    "every 250 h, for 8 h": OnDates(SOME_DEAD, 250.0, Time(8.0)),
    "in a varying time, up at first": OnDates(
        SOME_DEAD, 250.0, EIGHT, start=("up", 400.0)
    ),
    "at given times": OnDates(SOME_DEAD, (180.0, 250.0, 700.0), Time(8.0)),
    "guaranteed for more than one": OnDates(
        weibull(500.0, 1.5, offset=300.0, dead=0.4), 200.0
    ),
    "if old enough": OnDates(SOME_DEAD, 100.0, Time(8.0), older=330.0),
    # Back 10 h after the start, and old enough at the second date.
    "if old enough, replaced at first": OnDates(
        weibull(1000.0, 1.25, dead=0.05),
        229.0,
        Time(24.0),
        older=430.0,
        start=("replacement", 14.0),
    ),
}


@pytest.mark.parametrize("unit", ON_DATES.values(), ids=ON_DATES)
def test_units_some_dead_replaced_on_dates(unit):
    dates = unit.dates
    if not isinstance(dates, tuple):
        dates = dates * np.arange(1.0, 5.0)
    t = np.add.outer(np.array(dates), [0.0, 0.5, 8, 9, 24, 60]).ravel()
    for answer in compared(unit, np.append([0.5, 9.5, 10.5, 90], t), 0.5):
        assert not answer.check().missed, answer.check()


def test_dead_on_arrival_long_before_the_last_time_asked_for():
    """More than one in four dead on arrival, their repairs Weibull of shape
    0.46, some very long, and no live unit failing before 9,000 h: down for as
    many repairs as it takes, whatever later time is asked for with it. The
    share still in repair at that one was left out of the earlier ones."""
    dead, scale, shape = 0.2868, 26.3, 0.4565
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.LogNormal.from_params(
                    [6.686, 0.09975], f0=dead
                ),
                "repairability": surv.Weibull.from_params([scale, shape]),
            }
        },
    )
    times = np.array([10.0, 160.0])
    right = rbd.point_unavailability(times)
    # (Off a simulation of 2,000,000 units.)
    rng, n = np.random.default_rng(5), 2_000_000
    down, repairs = np.zeros(n), rng.geometric(1.0 - dead, n) - 1
    for k in range(int(repairs.max())):
        on = np.flatnonzero(repairs > k)
        down[on] += scale * rng.weibull(shape, len(on))
    found = np.mean(down[:, None] > times, axis=0)
    error = np.sqrt(found * (1.0 - found) / n)
    assert np.all(np.abs(right - found) < 4.0 * error)
    for last in (400.0, 1705.677, 5000.0):
        given = rbd.point_unavailability(np.append(times, last))[:2]
        np.testing.assert_allclose(given, right, rtol=1e-4)


@pytest.mark.parametrize(
    "name, seed",
    [
        # Few are put in soon after an upgrade: by then as few are down.
        ("kept_through_an_upgrade", 13),
        # All that fail do so from 345 h to 366 h, at which they are replaced.
        ("with_a_replacement_moved", 150003),
        # Put in as repairs of a few hours end, beside others over hundreds.
        ("kept_through_an_upgrade", 160005),
        ("kept_through_an_upgrade", 160018),
        ("kept_through_an_upgrade", 160045),
        # To a far better life, which leaves a hundredth of what is down.
        ("kept_through_an_upgrade", 300008),
        # All but a few of the new are in at once, and the few much later.
        ("kept_through_an_upgrade", 310008),
        # Where the new ones go in after repairs that may outlast the window.
        ("kept_through_an_upgrade", 300012),
    ],
)
def test_as_few_as_are_down(name, seed):
    pytest.importorskip("mpmath")  # (load() needs it)
    for answer in load()[f"on_a_lattice.{name}"].answers(seed):
        check = answer.check()
        assert not check.missed, check


def test_dead_on_arrival_and_no_live_one_fails():
    """Exponential repairs of 1.7 h, and live units guaranteed past the last
    time asked for: a closed form, down to its last digits."""
    dead, mean = 0.314, 1.7
    life = surv.Weibull.from_params([1000.0, 8.0], gamma=9000.0, f0=dead)
    repair = surv.Exponential.from_params([1.0 / mean])
    spec = {"reliability": life, "repairability": repair}
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    times = mean * np.array([1.0, 5.0, 20.0, 30.0, 38.0, 115.0])
    given = rbd.point_unavailability(times)
    right = dead * np.exp(-(1.0 - dead) * times / mean)
    np.testing.assert_allclose(given, right, rtol=3e-4, atol=1e-15)
