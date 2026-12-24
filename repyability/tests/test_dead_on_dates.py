"""Units that may be dead on arrival, replaced on dates (block replacement, on
condition, at given times) and repaired in no time.

A dead one fails as it is put in, and the next is put in at once, until one
works. So for each unit put in that works, ``ODDS`` that did not came before
it, on average: at 0, at each failure of one that works, and as each
replacement is over. Of an exponential life those that work fail at a constant
rate while up, so every value has a closed form; for lives that wear, see the
lattice's cases in ``test_on_a_lattice.py`` and ``accuracy.repairable``."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, NonRepairable, RepairableRBD
from repyability.rbd._block_replacement import block_availability
from repyability.rbd._point_availability import BlockCurve

RATE, DEAD, T = 1 / 500.0, 0.3, 100.0
ODDS = DEAD / (1 - DEAD)
#: Times about the dates, and just after what is done on them is over.
TIMES = np.array(
    [0.0, 1e-9, 5.0, 99.0, 100.0, 100.001, 104.0, 108.0, 109.0]
    + [200.0, 208.0, 250.0, 251.0, 258.0, 300.0, 430.0, 438.0, 439.0, 1000.0]
)
GIVEN = [100.0, 250.0, 430.0]
WAYS = {
    "block": {"interval": T, "policy": "block"},
    # (An exponential life is as likely to fail by the next inspection
    # however old it is: likelier than this, so each is replaced.)
    "on condition": {"interval": T, "policy": "condition", "threshold": 0.05},
    "at given times": {"replace_at": GIVEN},
}
MEAN = 5.0
TAKES = {
    "in no time": None,
    "in 8 h": surv.ExactEventTime.from_params([8.0]),
    "in a varying time": surv.Exponential.from_params([1 / MEAN]),
}


def life(rate=RATE, dead=DEAD):
    return surv.Exponential.from_params([rate], f0=dead)


def alone(spec, **options):
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec}, **options)


def spec(way, takes=None, own=None, repair="instant", **more):
    planned = dict(WAYS[way])
    if takes is not None:
        planned["duration"] = takes
    return {
        "reliability": own or life(),
        "repairability": repair,
        "preventive": planned,
        **more,
    }


def down_after(takes, s):
    """The chance that a replacement begun ``s`` before is not over, just
    after then and just before, and how long it has taken by then."""
    s = np.maximum(s, 0.0)
    if takes == "in no time":
        return 0.0 * s, 0.0 * s, 0.0 * s
    if takes == "in 8 h":
        return (s < 8.0) * 1.0, ((s > 0) & (s <= 8.0)) * 1.0, np.minimum(s, 8)
    lasts = np.exp(-s / MEAN)
    return lasts, np.where(s > 0, lasts, 0.0), MEAN * (1.0 - lasts)


def by_hand(way, takes, x, first=1.0, rate=RATE, odds=ODDS):
    """Down just after each ``x``, down by then, and its failures and
    replacements before, of a unit up from 0, put in then as ``first`` says:
    each date replaces it if it is up, as it is but for a replacement on a
    date before that is still going on."""
    dates = (
        np.array(GIVEN) if way == "at given times" else T * np.arange(1, 12)
    )
    up = np.ones(len(dates))
    for k in range(1, len(dates)):
        up[k] -= down_after(takes, dates[k] - dates[:k])[1] @ up[:k]
    since = np.subtract.outer(x, dates)
    after, just_before, lasted = down_after(takes, since)
    done, lasted = (since > 0) @ up, lasted @ up
    fails = rate * (x - lasted)
    # One that works was put in for each of these, but where it is awaited.
    put_in = (first + fails + done - just_before @ up) * (x > 0)
    return (after * (since >= 0)) @ up, lasted, fails + odds * put_in, done


def said(rbd, x, **state):
    """The same, by RePyability."""
    events = rbd.expected_events(x, **state)
    down = rbd.point_unavailability(x, **state)
    counts = events.node_failures["a"], events.node_preventive["a"]
    return down, events.node_downtime["a"], *counts


@pytest.mark.parametrize("takes", TAKES)
@pytest.mark.parametrize("way", WAYS)
def test_an_exponential_life_over_time(way, takes):
    rbd = alone(spec(way, TAKES[takes]))
    found, right = said(rbd, TIMES), by_hand(way, takes, TIMES)
    for mine, theirs in zip(found, right):
        np.testing.assert_allclose(mine, theirs, rtol=1e-6, atol=1e-12)
    # On its own, each of its failures is the system's.
    np.testing.assert_allclose(
        rbd.expected_failures(TIMES), right[2], rtol=1e-6, atol=1e-12
    )


@pytest.mark.parametrize("takes", TAKES)
@pytest.mark.parametrize("way", ["block", "on condition"])
def test_an_exponential_life_in_the_long_run(way, takes):
    rbd = alone(spec(way, TAKES[takes]))
    # Each date finds it up but for what is left of the replacement before.
    left = np.exp(-T / MEAN) if takes == "in a varying time" else 0.0
    done = 1.0 / (1.0 + left / (1.0 - left)) / T
    lasts = {"in no time": 0.0, "in 8 h": 8.0}.get(takes, MEAN)
    fails = RATE * (1.0 - lasts * done)
    failures = fails + ODDS * (fails + done)
    assert rbd.mean_unavailability() == pytest.approx(
        lasts * done, rel=1e-6, abs=1e-15
    )
    assert rbd.system_failure_frequency() == pytest.approx(failures, rel=1e-6)
    rates = rbd.node_action_rates()["a"]
    assert rates.corrective == pytest.approx(failures, rel=1e-6)
    assert rates.preventive == pytest.approx(done, rel=1e-6)


@pytest.mark.parametrize("T", [0.1, 1 / 3, 0.7, 23.0, 100.1, 20161.0])
@pytest.mark.parametrize("way", ["block", "on condition"])
def test_a_line_in_the_long_run_whatever_the_interval(way, T):
    """Two units in series, the second replaced at every other date of the
    first: each failure of either is the line's. A date is a multiple of an
    interval, which rounds up for some and down for others."""
    rate = 0.2 / T
    units = {"a": spec(way, own=life(rate)), "b": spec(way, own=life(rate))}
    units["a"]["preventive"]["interval"] = T
    units["b"]["preventive"]["interval"] = 2 * T
    line = RepairableRBD([("s", "a"), ("a", "b"), ("b", "t")], units)
    right = 2 * rate * (1 + ODDS) + ODDS / T + ODDS / (2 * T)
    assert line.system_failure_frequency() == pytest.approx(right, rel=1e-6)
    for node, dates in (("a", 1 / T), ("b", 1 / (2 * T))):
        cycle = line.replacement_cycle(node)
        fails = rate * (1 + ODDS) + ODDS * dates
        mean = cycle.failure_rate @ np.diff(cycle.phase) * dates
        assert mean == pytest.approx(fails, rel=1e-6)


def test_replacements_some_of_which_take_no_time():
    """Back at once with a chance, and after a varying time otherwise: the
    first are put in at an exact time, and the rest are not."""
    chance = 0.4
    takes = surv.Exponential.from_params([1 / MEAN], f0=chance)
    rbd = alone(spec("block", takes))
    left = (1 - chance) * np.exp(-T / MEAN)  # the date before's, still on
    done = 1.0 / (1.0 + left / (1.0 - np.exp(-T / MEAN))) / T
    fails = RATE * (1.0 - (1 - chance) * MEAN * done)
    right = fails + ODDS * (fails + done)
    assert rbd.system_failure_frequency() == pytest.approx(right, rel=1e-6)


def test_the_solver_by_itself():
    """From new, with no curve of its own up to the first date."""
    x = TIMES[TIMES < 500.0]
    at_once = surv.ExactEventTime.from_params([0.0])
    result = block_availability(life(), at_once, TAKES["in 8 h"], T, 500.0)
    events, right = BlockCurve(result).events(x), by_hand("block", "in 8 h", x)
    np.testing.assert_allclose(events["failures"], right[2], rtol=1e-6)
    np.testing.assert_allclose(events["preventive"], right[3], rtol=1e-6)


@pytest.mark.parametrize("way", WAYS)
def test_from_a_state(way):
    rbd = alone(spec(way, TAKES["in 8 h"]))
    # Up at an age: one that works, and none was put in at 0.
    up = {"a": NodeState(age=40.0)}
    right = by_hand(way, "in 8 h", TIMES, first=0.0)
    for mine, theirs in zip(said(rbd, TIMES, state=up), right):
        np.testing.assert_allclose(mine, theirs, rtol=1e-6, atol=1e-12)
    # 3 h into a replacement, so put in at 5 h: some are dead then.
    down = {"a": NodeState(alive=False, down_for=3.0, maintenance=True)}
    found = said(rbd, TIMES, state=down)
    out, by, fails, done = right
    lost = np.minimum(TIMES, 5.0)
    put_in = ODDS * (TIMES > 5.0)
    fails = fails - (1.0 + ODDS) * RATE * lost + put_in
    for mine, theirs in zip(
        found, (out + (TIMES < 5), by + lost, fails, done)
    ):
        np.testing.assert_allclose(mine, theirs, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("way", WAYS)
def test_lives_that_would_end_before_0_are_dead_on_arrival(way):
    # An exponential's is as long however old it is: one that starts g before
    # 0 is an ordinary one, but for the share that ends by then.
    before = 70.0
    early = surv.Exponential.from_params([RATE], gamma=-before)
    dead = life(dead=-np.expm1(-RATE * before))
    takes = TAKES["in 8 h"]
    mine = said(alone(spec(way, takes, own=early)), TIMES)
    theirs = said(alone(spec(way, takes, own=dead)), TIMES)
    for one, other in zip(mine, theirs):
        np.testing.assert_allclose(one, other, rtol=1e-9, atol=1e-12)


def test_a_part_that_wears_by_its_own_method():
    """``NonRepairable.cost_by_window`` follows the part's counts by the ages
    it is put in at, with no diagram."""
    wears = surv.Weibull.from_params([400.0, 2.5], f0=0.2)
    ends, dates = np.array([90.0, 150.0, 260.0, 300.0, 500.0]), GIVEN
    part = NonRepairable(wears, planned_cost=2.0, unplanned_cost=10.0)
    right = part.cost_by_window(ends, replace_at=dates).mean
    _, _, failures, done = said(alone(spec("at given times", own=wears)), ends)
    cost = np.diff(10.0 * failures + 2.0 * done, prepend=0.0)
    np.testing.assert_allclose(cost, right, rtol=1e-6)


def test_an_upgrade_that_keeps_the_unit_in_service():
    """The unit in service at 130 h stays until it fails or its date comes;
    those put in from then on fail at another rate, and fewer of them are
    dead on arrival."""
    upgrade = {
        "at": 130.0,
        "reliability": life(1 / 900.0, 0.1),
        "replace_in_service": False,
    }
    rbd = alone(spec("block", upgrade=upgrade))
    x = np.array([60.0, 130.0, 131.0, 160.0, 200.0, 201.0, 250.0, 330.0])
    until, odds = by_hand("block", "in no time", np.minimum(x, 130.0)), 1 / 9
    s = np.clip(x - 130.0, 0.0, 70.0)
    gone = -np.expm1(-RATE * s)  # the old unit has failed
    new = gone + (s - gone / RATE) / 900.0
    later = np.maximum(x - 200.0, 0.0)
    dates = np.ceil(later / T)  # (200 h among them)
    after = later / 900.0 * (1.0 + odds) + odds * dates
    right = until[2] + new + odds * new + after
    np.testing.assert_allclose(said(rbd, x)[2], right, rtol=1e-6)


#: A life that all but never ends in the times here, but as it starts.
LASTS = surv.Weibull.from_params([1e7, 2.0], f0=DEAD)
JOINED = {
    "in parallel": ([("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {}),
    "in series": ([("s", "a"), ("a", "b"), ("b", "t")], {}),
}


@pytest.mark.parametrize(
    "joined, takes, each",
    [
        # Each is taken out and put in while the other works.
        ("in parallel", "in no time", 0.0),
        ("in series", "in no time", 2 * ODDS),
        # Both are out, and back at one instant, a first: of the dead ones,
        # a's take the system down again if it needs either, and b's if it
        # needs both.
        ("in parallel", "in 8 h", ODDS),
        ("in series", "in 8 h", ODDS),
    ],
)
@pytest.mark.parametrize("way", WAYS)
def test_units_replaced_on_the_same_dates(way, joined, takes, each):
    edges, options = JOINED[joined]
    unit = spec(way, TAKES[takes], own=LASTS)
    if way == "on condition":
        # Likelier than this to fail by the next, however little it is.
        unit["preventive"]["threshold"] = 1e-12
    rbd = RepairableRBD(edges, {"a": unit, "b": dict(unit)}, **options)
    dates = GIVEN if way == "at given times" else T * np.arange(1, 5)
    done = 8.0 if takes == "in 8 h" else 0.0
    x = np.add.outer(np.array(dates) + done, [-1e-6, 0.0, 1e-6, 50.0])
    found = rbd.expected_failures(x.ravel()).reshape(x.shape)
    # (What falls on a time is not before it.)
    first = found[0, 0]
    before = each * np.arange(len(dates))[:, None]
    right = first + before + each * np.array([0.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(found, right, rtol=1e-7, atol=1e-7)
    if way != "at given times":
        frequency = rbd.system_failure_frequency()
        assert frequency == pytest.approx(each / T, rel=1e-7, abs=1e-9)


@pytest.mark.parametrize("way", WAYS)
def test_repairs_that_take_time_are_refused(way):
    rbd = alone(spec(way, repair=TAKES["in 8 h"]))
    with pytest.raises(NotImplementedError, match="where a repair takes time"):
        rbd.expected_events(500.0)
    route = rbd.analysis_routes()["expected_events"]
    assert route.route == "refused"
    assert "dead on arrival" in route.reason
    assert alone(spec(way)).analysis_routes()["expected_events"].route in (
        "exact",
        "numerical",
    )
