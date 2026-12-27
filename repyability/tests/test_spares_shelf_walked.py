"""A shelf of spares with replacement on condition, maintenance groups, a
shutdown's early renewals, and tests by repair crews (the maintenance
README's UC-235): the simulation against the rules as the guide states them,
walked here one event at a time by a program of its own, and against cycles
worked by hand."""

import copy
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from scipy.integrate import quad

from repyability import RepairableRBD
from repyability.rbd import _shelves
from repyability.tests.test_level_replacement import PROCESSES

E = surv.Exponential.from_params
W = surv.Weibull.from_params
PLAIN = {"control_variate": False, "conditional": False}


# -- the rules, walked -------------------------------------------------------


@dataclass
class Unit:
    """A unit by its rules: a Weibull life, a mean repair time (exponential),
    and a shelf; replaced at an age (``age``), on dates (``block``), or at
    the first of the looks every ``look`` that finds it likelier than
    ``likely`` to fail before the next; ``early``, the age from which a stop
    renews it; tested every ``test`` for a time ``testing``, its failures
    seen only so. Work planned takes ``off`` on average. ``life``: another
    life, by its quantiles."""

    scale: float
    shape: float
    repair: float
    stock: int
    lead: float
    age: float = math.inf
    block: Optional[float] = None
    look: Optional[float] = None
    likely: float = 0.0
    early: float = math.inf
    test: Optional[float] = None
    testing: float = 0.0
    off: float = 0.0
    life: Optional[Callable[[float], float]] = None
    # As it is walked.
    phase: str = "up"
    until: float = 0.0
    born: float = 0.0
    fails: float = 0.0
    spare: Optional[float] = None
    orders: tuple = ()
    down: float = 0.0
    since: float = 0.0
    asked: float = 0.0


def walk(units, horizon, rng, crews=None, stops=()):
    """Each unit's time down over ``[0, horizon)``: one history. ``stops``
    are a shutdown's dates (in no time), which renew units early as a group's
    stops do; without them, every unit is in one group, and each failure or
    planned task is a stop."""
    free = [math.inf if crews is None else crews]
    stops = sorted(stops)
    grouped = not stops and any(u.early < math.inf for u in units)

    def draw(mean):
        return rng.exponential(mean) if mean else 0.0

    def ordered(u, t):
        """When the spare of a demand at ``t`` is in."""
        coming = sorted(u.orders)
        ready = (
            t + u.lead
            if not u.stock
            else t if len(coming) < u.stock else max(t, coming[0])
        )
        u.orders = (*coming, t + u.lead)[-u.stock :] if u.stock else ()
        return ready

    def put_in(u, t):
        u.phase, u.born, u.spare = "up", t, None
        u.fails = t + (
            u.life(rng.random()) if u.life else u.scale * rng.weibull(u.shape)
        )
        plan(u, t)

    def plan(u, t):
        """When a unit that is up is next worked on, from ``t``."""
        if u.block:
            u.until = (math.floor(t / u.block + 1e-9) + 1) * u.block
        elif u.look:
            u.until = (math.floor(t / u.look + 1e-9) + 1) * u.look
        elif u.test:
            u.until = (math.floor(t / u.test + 1e-9) + 1) * u.test
        else:
            u.until = u.born + u.age

    def stopped(t, by):
        """A stop at ``t``: the others that are old enough are renewed, those
        whose spare is in."""
        for u in units:
            if u is by or u.phase != "up" or t - u.born < u.early:
                continue
            if min(u.fails, u.until) <= t:
                continue  # due now itself
            if u.spare is None and u.stock and len(u.orders) >= u.stock:
                if sorted(u.orders)[0] > t:
                    continue
            elif u.spare is None and not u.stock and u.lead:
                continue
            elif u.spare is not None and u.spare > t:
                continue
            if u.spare is None:
                ordered(u, t)
            planned(u, t)

    def goes_down(u, t, phase, until):
        u.phase, u.until, u.since = phase, until, t

    def planned(u, t):
        """A planned replacement, its spare in."""
        if u.off:
            goes_down(u, t, "work", math.inf)
            asks(u, t, draw(u.off))
        else:
            put_in(u, t)

    def asks(u, t, length, then="work"):
        """A job asks for a crew."""
        u.length, u.then, u.asked = length, then, t
        if free[0]:
            free[0] -= 1
            u.phase, u.until = then, t + length
        else:
            u.phase, u.until = "queue", math.inf

    def leaves(t):
        """A crew is free: the job that asked first."""
        free[0] += 1
        waiting = [u for u in units if u.phase == "queue"]
        if waiting:
            u = min(waiting, key=lambda u: u.asked)
            free[0] -= 1
            u.phase, u.until = u.then, t + u.length

    for u in units:
        put_in(u, 0.0)
    while True:
        by = min(
            units,
            key=lambda u: (
                min(u.fails, u.until) if u.phase == "up" else u.until
            ),
        )
        t = min(by.fails, by.until) if by.phase == "up" else by.until
        if stops and stops[0] <= t:
            t = stops.pop(0)
            if t >= horizon:
                break
            stopped(t, None)
            continue
        if t >= horizon:
            break
        u = by
        if u.phase == "up" and u.fails <= u.until:
            # It fails: seen at once, or by the next test.
            if u.test:
                goes_down(u, t, "hidden", 0.0)
                plan(u, t)
                continue
            ready = ordered(u, t) if u.spare is None else u.spare
            goes_down(u, t, "spare", max(ready, t))
            if ready <= t:
                asks(u, t, draw(u.repair))
            if grouped:
                stopped(t, u)
        elif u.phase == "up" and u.test:
            if u.testing:
                goes_down(u, t, "work", math.inf)
                u.fails += u.testing
                asks(u, t, u.testing, "tested")
            else:
                plan(u, t)
        elif u.phase == "up":
            # Planned work falls due, or its spare has come.
            if u.spare is None and u.look:
                a = t - u.born
                left = ((a + u.look) / u.scale) ** u.shape
                left -= (a / u.scale) ** u.shape
                if -math.expm1(-left) <= u.likely:
                    plan(u, t)
                    continue
            if u.spare is None:
                ready = ordered(u, t)
                if ready > t:
                    u.spare = u.until = ready
                    continue
            planned(u, t)
            if grouped:
                stopped(t, u)
        elif u.phase == "hidden":
            # A test finds it: the test is a crew's, and the repair after it
            # if the spare is in by then.
            u.spare = ordered(u, t)
            if u.testing:
                asks(u, t, u.testing, "found")
            elif u.spare > t:
                u.phase, u.until = "spare", u.spare
            else:
                asks(u, t, draw(u.repair))
        elif u.phase == "found":
            if u.spare <= t:
                u.phase, u.until = "work", t + draw(u.repair)
            else:
                u.phase, u.until = "spare", u.spare
                leaves(t)
        elif u.phase == "spare":
            asks(u, t, draw(u.repair))
        else:
            assert u.phase in ("work", "tested")
            u.down += t - u.since
            if u.phase == "tested":
                # Off line for its test it did not age.
                late = t - u.since - u.testing
                u.fails += late
                u.phase, u.born = "up", u.born + t - u.since
                plan(u, t)
            else:
                put_in(u, t)
            leaves(t)
    for u in units:
        if u.phase != "up":
            u.down += horizon - u.since
    return [u.down for u in units]


def spec(u, group=False):
    """The unit as a component's spec."""
    out = {
        "reliability": W([u.scale, u.shape]),
        "repairability": E([1 / u.repair]) if u.repair else "instant",
        "spares": {"stock": u.stock, "lead_time": u.lead},
    }
    if u.test:
        out["inspection"] = {"interval": u.test}
        if u.testing:
            out["inspection"]["duration"] = surv.ExactEventTime.from_params(
                u.testing
            )
        return out
    task = {"interval": u.block or u.look or u.age}
    if u.off:
        task["duration"] = E([1 / u.off])
    if u.block:
        task["policy"] = "block"
    if u.look:
        task |= {"policy": "condition", "threshold": u.likely}
    if group and u.early < math.inf:
        task["opportunity"] = u.early
    if task["interval"] < math.inf:
        out["preventive"] = task
    if group:
        out["group"] = "g"
    return out


def in_series(units, group=False, **options):
    names = [f"u{i}" for i in range(len(units))]
    return RepairableRBD(
        list(zip(["s", *names], [*names, "t"])),
        {name: spec(u, group) for name, u in zip(names, units)},
        **options,
    )


def agree(
    made,
    horizon,
    seed,
    walked=1500,
    runs=3000,
    build=in_series,
    options=None,
    **how,
):
    """Each unit's mean time down, walked and simulated, within 5 standard
    errors of the difference."""
    options = options or {}
    rng = np.random.default_rng(seed)
    rows = np.array([walk(made(), horizon, rng, **how) for _ in range(walked)])
    rbd = build(made(), **options)
    lines = rbd.simulate_timelines(horizon, mc_samples=runs, seed=seed)
    down = np.array([lines.components[n].downtime for n in rbd.components]).T
    ours, theirs = rows.mean(axis=0), down.mean(axis=0)
    error = np.sqrt(
        rows.var(axis=0, ddof=1) / walked + down.var(axis=0, ddof=1) / runs
    )
    assert np.all(np.abs(ours - theirs) <= 5 * error), (ours, theirs, error)
    return ours, theirs, error


def drawn(seed, **more):
    """A unit drawn for a kind of maintenance."""
    rng = np.random.default_rng(seed)
    return dict(
        scale=float(rng.uniform(600, 1500)),
        shape=float(rng.uniform(1.0, 3.0)),
        repair=float(rng.uniform(5, 40)),
        stock=int(rng.integers(0, 3)),
        lead=float(rng.uniform(100, 700)),
        **more,
    )


HORIZON = 5000.0


@pytest.mark.parametrize("seed", range(4))
def test_replacement_on_condition(seed):
    off = [0.0, 12.0][seed % 2]
    agree(
        lambda: [
            Unit(
                **{**drawn(seed), "shape": 2.5},
                look=200.0,
                likely=0.1,
                off=off,
            )
        ],
        HORIZON,
        seed,
    )


@pytest.mark.parametrize("seed", range(6))
def test_a_maintenance_group(seed):
    # Two or three units that each other's stops renew: by age, once they are
    # old enough, and one in three on dates of its own, which only opens them.
    def made():
        rng = np.random.default_rng(100 + seed)
        out = []
        for i in range(2 + seed % 2):
            due = (
                {"block": 500.0}
                if i == 2
                else {
                    "age": 600.0 + 50 * i,
                    "early": float(rng.uniform(150, 400)),
                }
            )
            off = float(rng.choice([0.0, 10.0]))
            out.append(Unit(**drawn(10 * seed + i), **due, off=off))
        return out

    agree(
        made,
        HORIZON,
        seed,
        options={"group": True, "maintenance_groups": {"g": {}}},
    )


@pytest.mark.parametrize("seed", range(3))
def test_a_shutdown_s_early_renewals(seed):
    dates = [700.0 * k for k in range(1, 8)]

    def made():
        return [
            Unit(**drawn(20 + 2 * seed + i), age=900.0 + 60 * i, early=300.0)
            for i in range(2)
        ]

    shut = {
        "period": 700.0,
        "duration": 0.0,
        "scope": ["u0", "u1"],
        "opportunistic": {"u0": 300.0, "u1": 300.0},
    }
    agree(
        made, HORIZON, seed, stops=dates, options={"shutdowns": {"stop": shut}}
    )


@pytest.mark.parametrize("seed", range(6))
def test_tests_by_repair_crews(seed):
    # Two or three tested units and one whose failures are seen, one crew.
    def made():
        rng = np.random.default_rng(200 + seed)
        testing = [0.0, 15.0][seed % 2]
        out = [
            Unit(
                **{
                    **drawn(30 + 5 * seed + i),
                    "lead": float(rng.uniform(10, 300)),
                },
                test=250.0 + 50 * i,
                testing=testing,
            )
            for i in range(1 + seed % 3)
        ]
        return [*out, Unit(**{**drawn(35 + 5 * seed), "repair": 60.0})]

    agree(made, HORIZON, seed, crews=1, options={"repair_crews": 1})


# -- by hand, with lives and repairs of fixed lengths ------------------------

FIXED = surv.ExactEventTime.from_params


def fixed(life, repair=None, stock=0, lead=0.0, **more):
    return {
        "reliability": FIXED(life),
        "repairability": "instant" if repair is None else FIXED(repair),
        "spares": {"stock": stock, "lead_time": lead},
        **more,
    }


def played(rbd, horizon):
    """The one history of a diagram whose times are all fixed: when each
    component goes down and comes back."""
    lines = rbd.simulate_timelines(horizon, mc_samples=1, seed=0)
    return {
        node: [round(float(t), 9) for t in lines.components[node][0].changes]
        for node in rbd.components
    }


def one(**p):
    return RepairableRBD([("s", "p"), ("p", "t")], {"p": p})


LOOK = {"policy": "condition", "interval": 300.0, "threshold": 0.5}


def test_a_unit_found_due_waits_for_its_spare_by_hand():
    # A life of 1,000 h looked at every 300: at 900 it will not last to 1,200,
    # and a spare is ordered. In 80 h it is in time, and the unit is replaced
    # at 980; the next is as old at 1,800 (820 h) and is replaced at 1,880.
    task = {**LOOK, "inspection_cost": 1.0, "cost": 100.0}
    costs = {"preventive": task, "replace_cost": 10_000.0}
    soon = one(**fixed(1000.0, lead=80.0, **costs))
    assert played(soon, 2500.0)["p"] == []
    # Looks at 300, 600, 900, 1200, 1500, 1800, 2100 and 2400, one each,
    # and two replacements.
    run = soon.cost(2500.0, mc_samples=2, seed=0, control_variate=False)
    assert run.mean == pytest.approx(8.0 + 200.0)
    counted = soon.simulate_timelines(2500.0, mc_samples=1, seed=0)
    assert counted.components["p"].failures.sum() == 0
    # In 250 h it is not: the unit fails at 1,000 and is down until 1,150,
    # with the spare ordered at 900. The next, looked at when 950 h old at
    # 2,100, fails at 2,150 and is down until 2,350.
    late = one(**fixed(1000.0, lead=250.0, **costs))
    assert played(late, 2500.0)["p"] == [1000.0, 1150.0, 2150.0, 2350.0]
    # The looks at 300, 600, 900, 1200, 1500, 1800, 2100 and 2400.
    run = late.cost(2500.0, mc_samples=2, seed=0, control_variate=False)
    assert run.mean == pytest.approx(8.0 + 20_000.0)


def test_a_replacement_on_condition_that_takes_time_by_hand():
    task = {**LOOK, "duration": FIXED(20.0)}
    rbd = one(**fixed(1000.0, lead=80.0, preventive=task))
    # Due at 900, its spare in at 980, back at 1,000; the next is 800 at
    # 1,800, likely to fail by 2,100: replaced from 1,880 to 1,900.
    assert played(rbd, 2500.0)["p"] == [980.0, 1000.0, 1880.0, 1900.0]


def test_a_group_s_stops_take_what_is_on_the_shelf_by_hand():
    # p fails every 490 h, and each time q, worked on from 300 h old, is
    # renewed if its one spare is in, which takes 600 h to come back: at 490;
    # not at 980 (it comes at 1,090); at 1,470, when q is 980 old, twenty
    # hours before its own date; not at 1,960; and at 2,450.
    q = fixed(
        1e6,
        stock=1,
        lead=600.0,
        preventive={
            "interval": 1000.0,
            "opportunity": 300.0,
            "duration": FIXED(5.0),
        },
        group="g",
    )
    p = {**fixed(490.0, stock=9), "group": "g"}
    rbd = RepairableRBD(
        [("s", "p"), ("p", "q"), ("q", "t")],
        {"p": p, "q": q},
        maintenance_groups={"g": {}},
    )
    assert played(rbd, 2500.0)["q"] == [490.0, 495, 1470.0, 1475, 2450.0, 2455]
    # With no spare held it never is: its own date's is ordered at 1,000, and
    # it is done when that comes, whatever stops there are by then.
    none = {**q, "spares": {"stock": 0, "lead_time": 600.0}}
    rbd = RepairableRBD(
        [("s", "p"), ("p", "q"), ("q", "t")],
        {"p": p, "q": none},
        maintenance_groups={"g": {}},
    )
    assert played(rbd, 2500.0)["q"] == [1600.0, 1605.0]


def test_a_shared_shelf_serves_a_group_in_its_order_by_hand():
    # One spare for q and r, both old enough as p fails: q has it, and r is
    # left for its own date.
    task = {"interval": 1000.0, "opportunity": 300.0, "duration": FIXED(5.0)}
    unit = {
        "reliability": FIXED(1e6),
        "repairability": "instant",
        "preventive": task,
        "group": "g",
    }
    rbd = RepairableRBD(
        [("s", "p"), ("p", "q"), ("q", "r"), ("r", "t")],
        {
            "p": {
                "reliability": FIXED(400.0),
                "repairability": "instant",
                "group": "g",
            },
            "q": unit,
            "r": unit,
        },
        maintenance_groups={"g": {}},
    )
    shelf = _shelves.Shelves(
        {"both": _shelves.shelf(1, 1e5)}, {"q": "both", "r": "both"}
    )
    down = played(_shelves.shelved(rbd, shelf), 1300.0)
    assert (down["q"], down["r"]) == ([400.0, 405.0], [])


def looked_after(q_life, q_repair):
    """p, of 1,000 h, tested every 300 for 10 by the one crew, its repair 20
    and its spare 50 away; and q beside it."""
    look = {"interval": 300.0, "duration": FIXED(10.0)}
    return RepairableRBD(
        [("s", "p"), ("p", "q"), ("q", "t")],
        {
            "p": fixed(1000.0, 20.0, lead=50.0, inspection=look),
            "q": fixed(q_life, q_repair, stock=9),
        },
        repair_crews=1,
    )


def test_a_crew_leaves_a_test_whose_spare_is_not_in_by_hand():
    # Off line for three tests of 10 h, p fails at 1,030. The test at 1,200
    # finds it by 1,210, and its spare comes at 1,250.
    p = [300.0, 310.0, 600.0, 610.0, 900.0, 910.0, 1030.0]
    # q fails at 1,205: the crew leaves p at 1,210, works on q for 30 h, and
    # is free for p's repair at 1,250.
    down = played(looked_after(1205.0, 30.0), 1400.0)
    assert down == {"p": [*p, 1270.0], "q": [1205.0, 1240.0]}
    # Of 60 h, q's repair keeps p waiting until 1,270.
    down = played(looked_after(1205.0, 60.0), 1400.0)
    assert down == {"p": [*p, 1290.0], "q": [1205.0, 1270.0]}
    # q fails first, at 1,195, and holds the crew until 1,255: p's test is
    # over at 1,265, its spare in, and the crew goes on with its repair.
    down = played(looked_after(1195.0, 60.0), 1400.0)
    assert down == {"p": [*p, 1285.0], "q": [1195.0, 1255.0]}


def test_a_crew_goes_on_from_a_test_before_the_jobs_that_wait_by_hand():
    # As above, q holds the crew until 1,255 and p's spare is in before its
    # test is over, at 1,265. r fails at 1,258: p's repair comes first, of a
    # job that the crew has begun, and r's from 1,285.
    rbd = looked_after(1195.0, 60.0)
    parts = rbd._init_args["components"]
    rbd = RepairableRBD(
        [("s", "p"), ("p", "q"), ("q", "r"), ("r", "t")],
        {**parts, "r": fixed(1258.0, 100.0, stock=9)},
        repair_crews=1,
    )
    down = played(rbd, 1400.0)
    assert down["p"][-1] == 1285.0
    assert down["r"] == [1258.0, 1385.0]


def test_a_test_in_no_time_holds_no_crew_by_hand():
    # Found at 1,200 in no time, p's repair asks for the crew at 1,250, when
    # q, which failed at 1,240, has it until 1,290.
    rbd = RepairableRBD(
        [("s", "p"), ("p", "q"), ("q", "t")],
        {
            "p": fixed(
                1000.0, 20.0, lead=50.0, inspection={"interval": 300.0}
            ),
            "q": fixed(1240.0, 50.0, stock=9),
        },
        repair_crews=1,
    )
    down = played(rbd, 1400.0)
    assert down == {"p": [1000.0, 1310.0], "q": [1240.0, 1290.0]}


# -- by its measured level ---------------------------------------------------


@pytest.mark.parametrize("name", ["gamma", "wiener"])
def test_a_level_found_past_the_limit_waits_for_its_spare(name):
    # Any level found is past a limit far below the first, so every unit is
    # due at its first look, and may fail before its spare comes, from the
    # level found then. It is a unit due at its first look whatever its
    # condition, with the process's own life, which walks as any other.
    process = PROCESSES[name]()
    lives = iter(process.qf(np.random.default_rng(6).random(30_000)))
    unit = Unit(
        1.0,
        1.0,
        repair=5.0,
        stock=0,
        lead=40.0,
        look=60.0,
        likely=-1.0,
        off=3.0,
        life=lambda u: next(lives),
    )

    def build(made):
        return one(
            reliability=process,
            repairability=E([1 / 5.0]),
            spares={"stock": 0, "lead_time": 40.0},
            preventive={
                "policy": "condition",
                "interval": 60.0,
                "level": 1e-9 if name == "gamma" else -1e9,
                "duration": E([1 / 3.0]),
            },
        )

    agree(lambda: [copy.copy(unit)], 600.0, 5, runs=300, build=build)


def test_a_unit_past_its_limit_fails_from_the_level_found():
    # Looked at when 60 h old and found past 25 of the 40 at which it fails,
    # a unit runs on for up to 40 h. Its first outage then ends at 100 h, as
    # the spare ordered at 60 comes, with the chance that a level past 25
    # grows to 40 by then: one not found so waits 40 h from its failure.
    process = PROCESSES["gamma"]()
    rate = 1 / process.beta
    found = stats.gamma(process.alpha * 60.0, scale=1 / rate)
    grown = stats.gamma(process.alpha * 40.0, scale=1 / rate)
    right, _ = quad(lambda y: found.pdf(y) * grown.sf(40.0 - y), 25.0, 40.0)
    rbd = one(
        reliability=process,
        repairability="instant",
        spares={"stock": 0, "lead_time": 40.0},
        preventive={"policy": "condition", "interval": 60.0, "level": 25.0},
    )
    runs = 4000
    lines = rbd.simulate_timelines(101.0, mc_samples=runs, seed=8)
    ends = [line.changes[1:2] for line in lines.components["p"]]
    share = np.mean([len(end) == 1 and end[0] == 100.0 for end in ends])
    assert abs(share - right) < 5 * math.sqrt(right * (1 - right) / runs)
