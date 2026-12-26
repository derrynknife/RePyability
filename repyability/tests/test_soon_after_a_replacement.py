"""The hours after a planned replacement, when a unit's chance of being down
falls from that of a replacement under way to that of a new unit, many times
smaller, and bends within far less than a step of the solvers' grids: against
a chain of the unit's states followed exactly (``accuracy.systems``), or, for
a unit replaced at an age, its states' delay equations (``accuracy.by_age``),
whose every time is exponential, made of exponential stages or (at an age)
fixed, and against sums worked out here. Likewise the hours after a unit that
started in a repair is back, and in the first repairs of one that may be dead
on arrival."""

from collections import defaultdict
from itertools import product

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from scipy.integrate import quad
from scipy.linalg import expm

from repyability import NodeState, RepairableRBD
from repyability.tests.accuracy.by_age import ByAge, BySteps
from repyability.tests.accuracy.systems import Stages, System, Unit

W = surv.Weibull.from_params
fixed = surv.ExactEventTime.from_params


def stages(k: int, mean: float, dead: float = 0.0) -> Stages:
    """A time of ``k`` stages, or none with the chance ``dead``."""
    return Stages(((1.0, k, k / mean),), dead)


LIFE = stages(3, 1000.0)
#: Soon after a replacement, in hours: far less than a grid's step, about a
#: step, and many.
SOON = np.array([0, 1, 2, 5, 20, 60, 250, 1000, 5000]) / 16

KINDS = {
    "block, in no time": Unit(LIFE, stages(1, 0.5), replaced=(200 * 16, None)),
    "block, in a short time": Unit(
        LIFE, stages(2, 5.0), replaced=(700 * 16, stages(1, 0.5))
    ),
    "block, in a long time": Unit(
        LIFE, stages(2, 0.05), replaced=(700 * 16, stages(3, 40.0))
    ),
    "at given times": Unit(
        LIFE, stages(1, 0.3), replaced=((160 * 16, 900 * 16), stages(2, 1.0))
    ),
    "at given times, in no time": Unit(
        LIFE, stages(2, 0.1), replaced=((900 * 16, 1000 * 16), None)
    ),
    "on condition": Unit(
        LIFE, stages(1, 0.5), on_condition=(300 * 16, 700 * 16, stages(1, 2.0))
    ),
    "on condition, in no time": Unit(
        LIFE, stages(2, 5.0), on_condition=(100 * 16, 450 * 16, None)
    ),
    "on condition, rarely inspected": Unit(
        LIFE, stages(1, 0.5), on_condition=(4000 * 16, 200 * 16, 6 * 16)
    ),
}


@pytest.mark.parametrize("unit", KINDS.values(), ids=KINDS)
def test_the_hours_after_a_replacement(unit):
    system = System({"c": unit}, [("s", "c"), ("c", "t")], step=1 / 16)
    every = (unit.replaced or unit.on_condition)[0]
    after = every if isinstance(every, tuple) else every * np.array([1, 2, 9])
    steps = np.unique(np.add.outer(after, (SOON * 16).astype(int)))
    at = system.chain().follow(
        steps, system.step, system.schedule(int(steps[-1]))
    )
    rbd, t = system.rbd(), steps / 16
    down = at.probability(lambda states: states[0][0] != "up")
    assert rbd.point_unavailability(t) == pytest.approx(down, rel=2e-4)
    events = rbd.expected_events(t)
    for ours, count in (
        (events.node_failures, "failures"),
        (events.node_preventive, "preventive"),
        (events.node_downtime, "downtime"),
    ):
        right = at.count(("c", count))
        assert ours["c"] == pytest.approx(right, rel=2e-5, abs=1e-15)


@pytest.mark.parametrize("limit", [40.0, 300.0])
@pytest.mark.parametrize("repair", [0.01, 5.0, 400.0])
@pytest.mark.parametrize("every", [1000.0, 3000.0, 9000.0])
def test_the_first_inspection_of_a_unit_rarely_inspected(every, repair, limit):
    """Repaired in a fixed time: up at the inspection and past the age
    ``limit``, it is replaced. The unit there is the first or, put into
    service ``u`` after it, the ``j``-th after it, after ``j`` lives (stages
    enough for them all) and ``j`` repairs."""
    k, rate = 3, 3 / 1000.0
    life = stats.gamma(k, scale=1 / rate)
    x, w = np.polynomial.legendre.leggauss(400)
    replaced, failures = life.sf(every), 0.0
    for j in range(1, 40):
        lives = stats.gamma(j * k, scale=1 / rate)
        failures += lives.cdf(every - (j - 1) * repair)
        half = 0.5 * max(every - limit - j * repair, 0.0)
        since = half * (1.0 + x)  # the j-th failure, but for the repairs
        up = life.sf(every - j * repair - since)
        replaced += half * np.sum(w * lives.pdf(since) * up)
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": surv.Gamma.from_params([k, rate]),
                "repairability": surv.ExactEventTime.from_params(repair),
                "preventive": {
                    "policy": "condition",
                    "interval": every,
                    "threshold": 1 - life.sf(limit + every) / life.sf(limit),
                    "duration": surv.ExactEventTime.from_params(2.0),
                },
            }
        },
    )
    events = rbd.expected_events([every, every + 1e-6])
    assert events.node_preventive["c"][0] == 0.0
    assert events.node_preventive["c"][1] == pytest.approx(replaced, rel=1e-5)
    assert events.node_failures["c"][0] == pytest.approx(failures, rel=1e-6)


BY_AGE = {
    # (The second of these is where 0.559% down was given as 0.776%.)
    "in no time": ByAge(stages(4, 1000.0), stages(1, 0.3), 400.0),
    "in a short time": ByAge(LIFE, stages(2, 5.0), 600.0, time=stages(1, 3.0)),
    "in a shorter time than a repair": ByAge(
        stages(2, 1000.0), stages(1, 40.0), 250.0, time=stages(2, 0.05)
    ),
    "in a long time": ByAge(LIFE, stages(1, 0.5), 500.0, time=stages(1, 70.0)),
    "from an age, in no time": ByAge(
        LIFE, stages(2, 0.1), 900.0, parts=1, whole=3
    ),
    "from an age, in a short time": ByAge(
        stages(1, 1000.0), stages(2, 2.0), 700.0, stages(1, 0.4), 1, 2
    ),
}


@pytest.mark.parametrize("unit", BY_AGE.values(), ids=BY_AGE)
def test_the_hours_after_a_unit_comes_to_its_age(unit):
    """Within the accuracy standard's 0.1% from the instant it does, the
    first time and the later ones: by then units that failed before have
    come to their ages too, one after another, and more fail."""
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": unit.spec()})
    state = {"c": NodeState(age=unit.age)} if unit.age else None
    visits = unit.at * np.array([1, 2, 3, 6]) - unit.age
    t = np.unique(np.add.outer(visits, SOON[SOON < 0.5 * unit.at]))
    down, _ = unit.values(t)
    ours = rbd.point_unavailability(t, state=state)
    assert ours == pytest.approx(down, rel=1e-3)
    # (A count leaves out what falls at the time itself.)
    t = t[~np.isin(t, visits)]
    events = rbd.expected_events(t, state=state)
    for ours, count in (
        (events.node_failures, "failures"),
        (events.node_preventive, "preventive"),
        (events.node_downtime, "downtime"),
    ):
        right = unit.values(t)[1][count]
        assert ours["c"] == pytest.approx(right, rel=2e-5)


def alone(spec, **more) -> RepairableRBD:
    return RepairableRBD([("s", "c"), ("c", "t")], {"c": spec}, **more)


def beside(times, exactly=(0.0,)):
    """Times just before each of ``times``, at it (and, more, at each of
    ``exactly`` after it), and ever longer after it."""
    after = np.array([-20.0, -1.0, -1 / 16, *exactly, 1 / 16, 1.0, 5.0, 30.0])
    t = np.unique(np.add.outer(times, after))
    return t[t > 0.0]


def as_followed(unit, t, spec=None):
    """A unit's chance of being down at ``t`` and what is counted of it by
    then, beside its reference's: within the accuracy standard's 0.1%, and
    the counts much closer."""
    rbd = alone(spec or unit.spec())
    state = {"c": unit.state} if unit.state else None
    down, counts = unit.values(t)
    ours = rbd.point_unavailability(t, state=state)
    assert ours == pytest.approx(down, rel=1e-3, abs=1e-15)
    events = rbd.expected_events(t, state=state)
    for ours, count in (
        (events.node_failures, "failures"),
        (events.node_preventive, "preventive"),
        (events.node_downtime, "downtime"),
    ):
        assert ours["c"] == pytest.approx(counts[count], rel=2e-5, abs=1e-14)


# Down at 0 in a repair or in the replacement: 200 h or so after it is back, a
# unit that has not failed comes to its age.
AT_WORK = {
    "in a repair, all fixed": BySteps(
        stages(2, 1000.0), 8, 200, 2, down=("repair", 3.0)
    ),
    "in a repair of a fixed time": BySteps(
        LIFE, 40, 250, stages(2, 4.0), down=("repair", 15.0)
    ),
    "in a replacement of a fixed time": BySteps(
        LIFE, stages(2, 20.0), 300, 10, down=("task", 4.0)
    ),
    "in a repair, replaced in a fixed time": BySteps(
        LIFE, stages(2, 20.0), 300, 10, down=("repair", 6.0)
    ),
    "in a repair, replaced in a time that varies": ByAge(
        LIFE, stages(2, 20.0), 300.0, stages(1, 3.0), down=("repair", 12.0)
    ),
    "in a repair, replaced in no time": ByAge(
        LIFE, stages(1, 2.0), 300.0, down=("repair", 1.0)
    ),
    "in a replacement": ByAge(
        LIFE, stages(1, 0.5), 500.0, stages(2, 3.0), down=("task", 2.0)
    ),
}


@pytest.mark.parametrize("unit", AT_WORK.values(), ids=AT_WORK)
def test_a_unit_at_work_at_first_comes_to_its_age_later(unit):
    """Known exactly or not, by as long as the work is: in its first hours,
    and near the first visits (on the mean)."""
    time = getattr(unit, unit.down[0] if unit.down[0] == "repair" else "time")
    each = unit.time if isinstance(unit.time, int) else None
    rest = time - unit.down[1] if isinstance(time, int) else 0.0
    if each is None:
        each = unit.time.mean if unit.time else 0.0
    visits = rest + unit.every + (unit.every + each) * np.arange(3)
    as_followed(unit, np.r_[0.5, 3.0, 12.0, beside(visits, (0.0, 2.0))])


# Units that may be dead on arrival: most of those down soon after a
# replacement are.
DEAD = {
    "in no time, repaired in a fixed one": BySteps(
        stages(3, 1000.0, 0.1), 10, 500, 0
    ),
    "in a fixed time": BySteps(
        stages(3, 1000.0, 0.1), stages(2, 20.0), 300, 10
    ),
    "in a time that varies, repaired in a fixed one": BySteps(
        stages(3, 1000.0, 0.3), 10, 300, stages(2, 4.0)
    ),
    "in a time that varies": ByAge(
        stages(3, 1000.0, 0.2), stages(1, 20.0), 400.0, stages(1, 3.0)
    ),
    "in a time that varies, two in five dead": ByAge(
        stages(1, 1000.0, 0.4), stages(1, 20.0), 100.0, stages(2, 10.0)
    ),
    "in no time": ByAge(stages(2, 1000.0, 0.3), stages(2, 5.0), 400.0),
    "from an age": ByAge(
        stages(2, 1000.0, 0.1), stages(1, 5.0), 450.0, stages(2, 2.0), 1, 3
    ),
    "from a repair of a fixed time": BySteps(
        stages(2, 1000.0, 0.2), 8, 200, 2, down=("repair", 3.0)
    ),
    "from a repair": ByAge(
        stages(2, 1000.0, 0.2),
        stages(2, 20.0),
        300.0,
        stages(1, 3.0),
        down=("repair", 12.0),
    ),
}


@pytest.mark.parametrize("unit", DEAD.values(), ids=DEAD)
def test_a_unit_that_may_be_dead_on_arrival_replaced_at_an_age(unit):
    """In its first repairs, and in those after its first visits."""
    rest = 0.0
    if unit.down and isinstance(unit.repair, int):
        rest = unit.repair - unit.down[1]
    each = unit.time if isinstance(unit.time, int) else 0.0
    visits = rest - unit.age + unit.every + (unit.every + each) * np.arange(3)
    repairs = (0.0, 10.0, 20.0) if isinstance(unit.repair, int) else (0.0,)
    t = beside(np.r_[rest, visits], repairs)
    if not isinstance(unit, BySteps):
        # (This reference counts what falls at a time as before it.)
        t = t[~np.isin(t, np.r_[0.0, visits])]
    as_followed(unit, t)


@pytest.mark.parametrize(
    "dead, at_work", [(0.0, True), (0.3, True), (0.3, False), (0.05, False)]
)
def test_a_unit_put_in_late_comes_to_its_age_as_late(dead, at_work):
    """Of a life that cannot end for 20,000 h, replaced at the age of 5,000 h
    in 5 h, and repaired in 10 h, both exponential. It is in its repair at 0,
    or new and dead on arrival with the chance ``dead``, as each one after
    it: so the first live one is put in after a time of a constant rate, and
    comes to its age as long after 5,000 h."""
    age, done = 5000.0, 1 / 5
    live = (1.0 - dead) / 10  # the rate at which a live one is put in
    late = 1.0 if at_work else dead
    # From 5,000 h on: the first live one is still to come to its age, or in
    # its replacement; the next is up, or in a repair; and how long it is
    # down for.
    moves = np.array(
        [
            [-live, live, 0.0, 0.0, 0.0],
            [0.0, -done, done * (1.0 - dead), done * dead, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, live, -live, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    # (A window's end is not in it: nor are the replacements at 5,000 h.)
    since = np.array([0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0])
    at = np.array([expm(moves * s)[:2].T @ [late, 1.0 - late] for s in since])
    before = np.array([3.0, 30.0, 4990.0, 4999.0])
    t = np.r_[before, age + since]
    down = np.r_[late * np.exp(-live * before), at[:, 1] + at[:, 3]]
    downtime = late * -np.expm1(-live * np.r_[before, age + 0.0 * since])
    downtime = downtime / live + np.r_[0.0 * before, at[:, 4]]
    replaced = np.r_[0.0 * before, 0.0, 1.0 - at[1:, 0]]

    rbd = alone(
        {
            "reliability": W([10000.0, 2.0], gamma=20000.0, f0=dead),
            "repairability": surv.Exponential.from_params([1 / 10]),
            "preventive": {
                "interval": age,
                "duration": surv.Exponential.from_params([done]),
            },
        }
    )
    state = {"c": NodeState(alive=False)} if at_work else None
    assert rbd.point_unavailability(t, state=state) == pytest.approx(
        down, rel=1e-5, abs=1e-15
    )
    events = rbd.expected_events(t, state=state)
    assert events.node_preventive["c"] == pytest.approx(
        replaced, rel=1e-6, abs=1e-14
    )
    assert events.node_downtime["c"] == pytest.approx(downtime, rel=1e-6)


@pytest.mark.parametrize("down", [None, ("repair", 4.0)])
@pytest.mark.parametrize("repair", [10, stages(2, 10.0)])
def test_the_first_repairs_of_a_unit_dead_on_arrival(repair, down):
    """Never replaced: repaired in a fixed time it is back, and maybe dead
    again, at each multiple of it."""
    life = stages(2, 1000.0, 0.3)
    if repair == 10:
        unit = BySteps(life, repair, 5000, down=down)
    else:
        unit = ByAge(life, repair, 5000.0, down=down)
    spec = unit.spec()
    del spec["preventive"]
    rest = 6.0 if down else 10.0
    as_followed(unit, beside(rest + 10.0 * np.arange(6)), spec)


def test_the_costs_of_units_dead_on_arrival_at_the_ages():
    """A unit of a million hours, but dead on arrival with the chance 5%,
    replaced every 1,000 h and repaired in no time: each unit put in fails 5%
    / 95% times on the mean before a live one is in, and what falls on a
    window's end is not in it."""
    spec = {
        "reliability": W([1e6, 3.0], f0=0.05),
        "repairability": "instant",
        "replace_cost": 1000.0,
        "preventive": {"interval": 1000.0, "cost": 100.0},
    }
    windows = np.array([4999.0, 5000.0, 5000.0 * (1.0 + 1e-11), 5001.0])
    put_in = np.array([5, 5, 6, 6])
    cost = alone(spec).expected_cost(windows).mean
    right = 1000.0 * put_in * 0.05 / 0.95 + 100.0 * (put_in - 1)
    # (A unit that is live fails within its 1,000 h once in a billion.)
    assert cost == pytest.approx(right, rel=1e-7)


@pytest.mark.parametrize("takes", [0, 2])
@pytest.mark.parametrize("needed", [1, 2])
def test_units_put_in_at_one_instant_come_one_at_a_time(needed, takes):
    """Two units alike, one or both needed, that never fail but may be dead
    on arrival, replaced at the same instants: hour by hour, over what each
    of the two may be, up or down and for how many hours yet. A dead one
    fails before the next is in: replaced in no time, the next is still up;
    else it is still down for its replacement, and an outage of no length
    counts."""
    dead, age, repair, hours = 0.1, 30, 3, 100
    life = W([1e9, 3.0], f0=dead)
    spec = {
        "reliability": life,
        "repairability": fixed(float(repair)),
        "preventive": {"interval": float(age)},
    }
    if takes:
        spec["preventive"]["duration"] = fixed(float(takes))
    if needed == 1:
        edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    else:
        edges = [("s", "a"), ("a", "b"), ("b", "t")]
    rbd = RepairableRBD(edges, {"a": dict(spec), "b": dict(spec)})

    ways = {True: (dead, (False, repair)), False: (1.0 - dead, (True, age))}
    chance, total = {}, 0.0
    for a, b in product(ways.values(), repeat=2):
        chance[a[1], b[1]] = a[0] * b[0]
        total += a[0] * b[0] * (a[1][0] + b[1][0] < needed)
    down, failures = [], []
    for hour in range(hours):
        if hour:
            before, chance = chance, defaultdict(float)
            for units, share in before.items():
                units = [(up, left - 1) for up, left in units]
                if takes:  # they stop together
                    units = [
                        (False, takes) if u == (True, 0) else u for u in units
                    ]
                each = {tuple(units): share}
                for k in (0, 1):
                    after = defaultdict(float)
                    for units, share in each.items():
                        if units[k][1] > 0:
                            after[units] += share
                            continue
                        other = units[1 - k][0]
                        for is_dead, (part, new) in ways.items():
                            pair = [units[0], units[1]]
                            pair[k] = new
                            after[tuple(pair)] += share * part
                            if is_dead and other + 1 >= needed > other:
                                total += share * part
                    each = after
                for units, share in each.items():
                    chance[units] += share
        down.append(
            sum(p for (a, b), p in chance.items() if a[0] + b[0] < needed)
        )
        failures.append(total)
    # (What falls on a window's end is not in it.)
    t = np.arange(hours) + 0.5
    assert rbd.point_unavailability(t) == pytest.approx(down, abs=1e-12)
    events = rbd.expected_events(t)
    assert events.system_failures == pytest.approx(failures, rel=1e-9)


@pytest.mark.parametrize("least", [1.0, 2.0, 5.0, 7.0])
def test_a_replacement_that_is_never_shorter_than(least):
    """Until then a replacement goes on whatever more it takes: as one that
    always takes longer. As many come to be replaced as reach the age."""
    life = surv.Weibull.from_params([500.0, 1.5])

    def plant(takes):
        preventive = {"interval": 200.0, "duration": takes}
        repair = surv.Exponential.from_params([0.1])
        spec = {"reliability": life, "repairability": repair}
        return alone({**spec, "preventive": preventive})

    varies = plant(surv.Gamma.from_params([2.0, 2.0 / 32.0], gamma=least))
    longer = plant(surv.ExactEventTime.from_params([10.0]))
    t = 200.0 + least * np.array([0.01, 0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        varies.point_unavailability(t), longer.point_unavailability(t), 1e-6
    )

    def each(rbd, end):
        events = rbd.expected_events(end)
        return [
            events.node_preventive["c"],
            events.node_failures["c"],
            events.node_downtime["c"],
        ]

    reached = float(life.sf(200.0))
    assert each(varies, t[0])[0] == pytest.approx(reached, 1e-6)
    for end in t:
        np.testing.assert_allclose(each(varies, end), each(longer, end), 1e-6)
    # As good as the same, for as good as the same least time.
    near = plant(
        surv.Gamma.from_params([2.0, 2.0 / 32.0], gamma=least * (1 + 1e-6))
    )
    for end in (300.0, 650.0):
        np.testing.assert_allclose(each(varies, end), each(near, end), 1e-5)


@pytest.mark.parametrize("shape", [0.5, 1.0, 1.5, 3.0])
def test_as_later_replacements_of_a_least_length_begin(shape):
    """The second begins as long past its earliest as the first took more than
    its least, and the third as the two did together: from the first seconds,
    when next to none has begun."""
    age, least = 100.0, 2.0
    past = surv.Gamma.from_params([shape, 1.0], gamma=least)
    plant = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Exponential.from_params([1e-15]),
                "repairability": "instant",
                "preventive": {"interval": age, "duration": past},
            }
        },
    )
    since = np.array([1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 1.9])
    for before in (1, 2):
        begins = before * (age + least) + age
        t = begins + since
        # (As far as each time is asked for, and one failed soon enough to be
        # replaced later is among a unit's 1e-15 an hour.)
        begun = stats.gamma(before * shape).cdf(t - begins)
        np.testing.assert_allclose(
            plant.point_unavailability(t), begun, 2e-5, 1e-14
        )


def test_a_unit_back_from_its_repair_at_five_hours_replaced_at_205():
    """In a repair of exactly 8 h, 3 h in; replaced at the age of 200 h for
    exactly 2 h: down where a first or a second failure is in its repair, or
    in the replacement; and what a window that ends at an instant leaves
    out."""
    life = W([1000.0, 2.0])
    rbd = alone(
        {
            "reliability": life,
            "repairability": fixed(8.0),
            "replace_cost": 1000.0,
            "preventive": {
                "interval": 200.0,
                "duration": fixed(2.0),
                "cost": 100.0,
            },
        }
    )
    state = {"c": NodeState(alive=False, down_for=3.0)}

    def F(age):
        return float(np.ravel(life.ff(np.clip(age, 0.0, 200.0)))[0])

    def second(age):
        """The chance of a second failure by an age of the first unit."""
        return quad(
            lambda u: float(np.ravel(life.df(u))[0]) * F(age - 8.0 - u),
            0.0,
            min(max(age - 8.0, 0.0), 200.0),
            epsabs=1e-13,
        )[0]

    t = np.array([204.9, 204.99, 205.0, 205.1, 206.99, 207.0, 207.1, 208.0])
    # A new unit fails from 207 h on, and is in its repair at 207.1 and 208.
    down = [
        F(x - 5.0)
        - F(x - 13.0)
        + second(x - 5.0)
        - second(x - 13.0)
        + (1.0 - F(200.0)) * (F(x - 207.0) if x >= 207.0 else x >= 205.0)
        for x in t
    ]
    ours = rbd.point_unavailability(t, state=state)
    # (Two failures and a third within 200 h: 5e-5 of what is down.)
    assert ours == pytest.approx(down, rel=1e-4)

    ends = 205.0 * np.array([1.0 - 1e-11, 1.0, 1.0 + 1e-11])
    planned = (1.0 - F(200.0)) * np.array([0.0, 0.0, 1.0])
    events = rbd.expected_events(ends, state=state)
    assert events.node_preventive["c"] == pytest.approx(planned, rel=1e-12)
    assert events.system_planned_outages == pytest.approx(planned, rel=1e-12)
    failures = events.node_failures["c"]
    assert failures == pytest.approx(F(200.0) + second(200.0), rel=1e-4)
    cost = rbd.expected_cost(ends, state=state).mean
    assert cost == pytest.approx(1000.0 * failures + 100.0 * planned)


@pytest.mark.parametrize("tenths, ages", [(41, 2.5), (51, 5.5), (82, 2.5)])
def test_a_value_is_the_same_whatever_is_asked_for_after_it(tenths, ages):
    """Of a time some steps of the unit's grid after 0, by a division that
    rounds to just before their number: the last time asked for, it was
    given the long run's value, 0.0196 for 0.0001."""
    age = 0.1 * tenths
    rbd = alone(
        {
            "reliability": W([20.0 * age, 2.0]),
            "repairability": surv.Exponential.from_params([100.0 / age]),
            "preventive": {
                "interval": age,
                "duration": surv.Exponential.from_params([50.0 / age]),
            },
        }
    )
    t = ages * age
    last = rbd.point_unavailability(t)
    assert last == pytest.approx(
        rbd.point_unavailability([t, 1.3 * t])[0], rel=1e-9
    )


@pytest.mark.parametrize(
    "repair, down_for, t",
    [
        (surv.Exponential.from_params([0.05]), 10.0, [1e-6, 1e-5, 1e-4, 1e-3]),
        (surv.Gamma.from_params([3.0, 0.15]), 10.0, [1e-6, 1e-5, 1e-4, 1e-3]),
        (surv.LogNormal.from_params([2.7, 0.8]), 0.0, [0.1, 0.2, 0.3]),
    ],
)
def test_the_first_failures_of_a_unit_down_at_0(repair, down_for, t):
    """Replaced at an age: it is back at some time ``u`` of its repair, and
    has failed by ``t`` with its life's chance of failing in ``t - u``. Those
    back within a ten-millionth of its age were taken as one, and there were
    no failures at 1e-5 h, and 13% too many at 1e-4 h; after a repair that has
    just begun, 3.6% too few at 0.1 h."""
    life = W([500.0, 0.5])
    rbd = alone(
        {
            "reliability": life,
            "repairability": repair,
            "preventive": {"interval": 500.0},
        }
    )
    state = {"c": NodeState(alive=False, down_for=down_for)}
    left = float(np.ravel(repair.sf(np.array([down_for])))[0])
    # (On pieces that halve towards both ends, each by Gauss's rule.)
    x, weight = np.polynomial.legendre.leggauss(16)
    near = 0.5 ** np.arange(60, 0, -1.0)
    ends = np.concatenate([[0.0], near, 1.0 - near[-2:20:-1], [1.0]])
    half = 0.5 * np.diff(ends)
    u = (ends[:-1] + half + np.multiply.outer(x, half)).ravel()
    weight = np.multiply.outer(weight, half).ravel()
    right = [
        end
        * np.sum(
            weight
            * repair.df(down_for + end * u)
            * life.ff(end * (1.0 - u))
            / left
        )
        for end in t
    ]
    ours = rbd.expected_events([*t, 5000.0], state=state).node_failures["c"]
    assert ours[:-1] == pytest.approx(right, rel=5e-4, abs=0.0)
