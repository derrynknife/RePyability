"""Replacing a part at planned stops only if it is older than a threshold,
by calendar period (UC-70 and UC-113 of the schedule README).

The stops are a site's shutdowns on dates (``shutdown_spec`` from a
rule), each part's task ``{"shutdown": name, "older_than": X}``, and the
forecast ``events_by_period``, each part from its own age: an
exponential life against its closed form (no ageing, so a part is
replaced at a stop exactly when it has not failed for ``X``), and six
seals of different ages against a plain simulation of the same diagram.

Then the threshold in the running hours of a pump that runs part of the
time (UC-113): on a fixed share worked out, against the closed form; on
weekday shifts simulated, against the closed form and against the seal's
diagram in running hours, the stops at the hours the pump has run by them.
A seal that never fails shows the rule itself, stop by stop.
"""

import math
from datetime import datetime, timedelta

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD, UnitPlan
from repyability.maintenance import AtShutdown
from repyability.schedule import (
    DutyPlan,
    Recurrence,
    Shifts,
    UsageForecast,
    events_by_period,
    shutdown_spec,
)

START, END = "2027-01-01", "2028-01-01"
QUARTERLY = Recurrence.monthly(day=1, every=3, anchor=START)


def stops(duration: float = 12.0) -> dict:
    """A 12-hour stop on the first of each quarter: 1 January (the
    start), 1 April, 1 July and 1 October, and 1 January 2028 (the end)."""
    return shutdown_spec(QUARTERLY, START, END, duration=duration)


def test_the_stops_on_the_diagram_clock():
    assert stops()["times"] == [0.0, 2160.0, 4344.0, 6552.0, 8760.0]


@pytest.mark.parametrize("age", [0.0, 1000.0, 2500.0])
def test_a_constant_rate_against_its_closed_form(age):
    # With no ageing, a part is older than X at a stop exactly when it
    # has not failed (nor been replaced) in the X before it: exp(-lam X)
    # at each stop after the first X hours. Replaced, it is off line for
    # the stop's 12 hours, which takes them off its running.
    lam, threshold = 1.0 / 3000.0, 1500.0
    rbd = RepairableRBD(
        [("s", "seal"), ("seal", "t")],
        {
            "seal": {
                "reliability": surv.Exponential.from_params([lam]),
                "repairability": "instant",
                "repair_cost": 1000.0,
                "preventive": {
                    "shutdown": "quarterly",
                    "older_than": threshold,
                    "cost": 200.0,
                },
            }
        },
        shutdowns={"quarterly": stops()},
    )
    quarters = events_by_period(
        rbd,
        UsageForecast.calendar(START, END),
        period="quarter",
        unit="hours",
        state={"seal": NodeState(age=age)},
    )
    planned = quarters.events.node_preventive["seal"]
    replaced = math.exp(-lam * threshold)
    # The stop at the start itself is now, not ahead: the forecast starts
    # from each part's state then, so it replaces nothing, whatever the
    # part's age (as a task due at the start is not taken as done).
    want = np.array([0.0, replaced, replaced, replaced])
    np.testing.assert_allclose(planned, want, rtol=0.0, atol=2e-4)
    hours = np.diff([0.0, 2160.0, 4344.0, 6552.0, 8760.0])
    failures = quarters.events.node_failures["seal"]
    np.testing.assert_allclose(
        failures, lam * (hours - 12.0 * want), rtol=0.0, atol=2e-4
    )


def test_six_seals_of_different_ages_against_a_plain_simulation():
    ages = [0.0, 1500.0, 3000.0, 4500.0, 6000.0, 7500.0]
    names = [f"seal {k}" for k in range(len(ages))]
    seal = {
        "reliability": surv.Weibull.from_params([8000.0, 2.5]),
        "repairability": "instant",
        "repair_cost": 1000.0,
        "preventive": {
            "shutdown": "quarterly",
            "older_than": 4000.0,
            "cost": 200.0,
        },
    }
    edges = [("s", names[0])]
    edges += list(zip(names, names[1:])) + [(names[-1], "t")]
    rbd = RepairableRBD(
        edges,
        {name: dict(seal) for name in names},
        shutdowns={"quarterly": stops()},
    )
    state = {name: NodeState(age=age) for name, age in zip(names, ages)}
    months = events_by_period(
        rbd, UsageForecast.calendar(START, END), unit="hours", state=state
    )
    planned = sum(months.events.node_preventive[n] for n in names)
    failures = sum(months.events.node_failures[n] for n in names)
    # The planned replacements fall in the months the stops open.
    assert set(np.flatnonzero(planned > 0)) <= {0, 3, 6, 9}
    # Each seal on its own: the older it is, the likelier it goes first.
    own = [float(np.sum(months.events.node_preventive[n])) for n in names]
    assert own[-1] > own[0]
    expected = 1000.0 * failures.sum() + 200.0 * planned.sum()
    run = rbd.cost(
        8760.0, state=state, mc_samples=4000, seed=5, control_variate=False
    )
    assert abs(run.mean - expected) < 4.0 * run.mean_se
    exact = rbd.expected_cost(8760.0, state=state).mean
    assert exact == pytest.approx(expected, rel=1e-9)


# -- in running hours (UC-113) ----------------------------------------------

#: The stops: the first Saturday of each quarter at 06:00, when the pump is
#: off, for four hours; as hours from the start, and the hours the pump has
#: run by each: 2 January, 3 April, 3 July and 2 October (and 1 January
#: 2028, past the end).
SATURDAYS = shutdown_spec(
    Recurrence.monthly(weekday="Sat", nth=1, every=3, anchor=START),
    START,
    END,
    at="06:00",
    duration=4.0,
)
CLOCK = [30.0, 2214.0, 4398.0, 6582.0]
RAN = [16.0, 1056.0, 2096.0, 3136.0]
YEAR = 4176.0  # running hours in 2027
#: The pump runs Monday to Friday, 06:00 to 22:00.
WEEKDAYS = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(START, END)
SHARE = 80.0 / 168.0  # as a fixed share of the week
CALENDAR = UsageForecast.calendar(START, END)
#: A seal that never fails: what is left is the rule.
FOR_EVER = surv.Weibull.from_params([1e9, 3.0])


def pump(life, older_than, basis=None, duty=None, times=None, **preventive):
    """A pump whose seal of ``life`` (running hours) is changed at a stop
    once it is ``older_than``, counted in what ``basis`` says."""
    task = {"shutdown": "stop", "older_than": older_than, **preventive}
    if basis is not None:
        task["basis"] = basis
    seal = {
        "reliability": life,
        "repairability": "instant",
        "preventive": task,
    }
    if duty is not None:
        seal["duty"] = duty
    stops = SATURDAYS if times is None else {"times": times, "duration": 1e-9}
    return RepairableRBD(
        [("in", "seal"), ("seal", "out")],
        {"seal": seal},
        shutdowns={"stop": stops},
    )


def by_quarter(rbd, age=0.0, **runs):
    """The seals changed at the stops, and the failures, by quarter."""
    state = {"seal": NodeState(age=age)} if age else None
    quarters = events_by_period(
        rbd, CALENDAR, period="quarter", unit="hours", state=state, **runs
    ).events
    return quarters.node_preventive["seal"], quarters.node_failures["seal"]


def near(got, chances, runs, z=4.0):
    """Chances simulated by ``runs`` runs, within ``z`` standard errors."""
    chances = np.asarray(chances)
    error = np.sqrt(chances * (1.0 - chances) / runs)
    assert np.all(np.abs(got - chances) <= z * error + 1e-12), (got, chances)


def test_uc113_the_stops_and_the_hours_run_by_them():
    assert SATURDAYS["times"][:4] == CLOCK
    start = datetime.fromisoformat(START)
    ran = [WEEKDAYS.at(start + timedelta(hours=t))["hours"] for t in CLOCK]
    assert ran == RAN
    assert WEEKDAYS.by_period("year").usage["hours"] == (YEAR,)


@pytest.mark.parametrize(
    "basis, chance",
    [
        # exp(-1000 / 3000); on the calendar the last 1,000 hours before
        # each stop hold 480 running hours: exp(-480 / 3000).
        ("operating", 0.7165313105737893),
        ("calendar", 0.8521437889662113),
        (None, 0.8521437889662113),
    ],
)
def test_uc113_by_hand_on_weekday_shifts(basis, chance):
    # With no ageing a seal has run X hours at a stop exactly when the
    # pump's last X hours had neither a failure nor a change; the stops are
    # more than 1,000 running hours apart. Nothing is due on 2 January.
    rbd = pump(
        surv.Exponential.from_params([1.0 / 3000.0]),
        1000.0,
        basis,
        duty=WEEKDAYS.schedule(),
    )
    changed, failed = by_quarter(rbd, mc_samples=4000, seed=1)
    near(changed, [0.0, chance, chance, chance], 4000)
    # 4,176 running hours at 1 in 3,000, whatever is changed (a Poisson
    # count: its variance is its mean).
    mean = YEAR / 3000.0
    assert abs(failed.sum() - mean) <= 4.0 * math.sqrt(mean / 4000)


def test_uc113_on_a_fixed_share_it_is_worked_out():
    life = surv.Exponential.from_params([1.0 / 3000.0])
    counted = pump(life, 1000.0, "operating", duty=SHARE, cost=5.0)
    changed, failed = by_quarter(counted)
    chance = math.exp(-1000.0 / 3000.0)
    np.testing.assert_allclose(
        changed, [0.0, chance, chance, chance], rtol=0.0, atol=2e-4
    )
    # It is the threshold on the calendar, 1,000 / d, and every method
    # takes it as that.
    calendar = pump(life, 1000.0 / SHARE, duty=SHARE, cost=5.0)
    np.testing.assert_array_equal(by_quarter(calendar), (changed, failed))
    run = dict(t_simulation=8760.0, mc_samples=50, seed=3)
    np.testing.assert_array_equal(
        counted.cost(**run).samples, calendar.cost(**run).samples
    )
    # Left on the calendar, 1,000 hours hold 1,000 d running hours.
    changed, _ = by_quarter(pump(life, 1000.0, duty=SHARE))
    chance = math.exp(-1000.0 * SHARE / 3000.0)
    np.testing.assert_allclose(
        changed, [0.0, chance, chance, chance], rtol=0.0, atol=2e-4
    )


@pytest.mark.parametrize("age", [0.0, 300.0])
@pytest.mark.parametrize("older_than", [1000.0, 1100.0])
def test_uc113_a_seal_that_wears(older_than, age):
    # In running hours the pump always runs, and its stops come at the
    # hours it has run by them: a diagram that is worked out. A seal's age
    # at the start is in running hours, there and on the shifts.
    life = surv.Weibull.from_params([2000.0, 2.5])
    seal = NodeState(age=age)
    by_hand = pump(life, older_than, times=RAN).expected_events_by_window(
        [500.0, 1500.0, 2500.0, YEAR], state={"seal": seal}
    )
    want = by_hand.node_preventive["seal"]
    changed, failed = by_quarter(
        pump(life, older_than, "operating", duty=WEEKDAYS.schedule()),
        age=age,
        mc_samples=4000,
        seed=2,
    )
    near(changed, want, 4000)
    # At most a failure or two a run: their count's variance is under the
    # Poisson's, its mean.
    mean = by_hand.node_failures["seal"].sum()
    assert abs(failed.sum() - mean) <= 4.0 * math.sqrt(mean / 4000)


#: What the age is counted in, the threshold, and the stops that change a
#: seal which never fails. A seal put in at a stop is, at the next, exactly
#: 1,040 running hours old, and 2,180 on the calendar: the 2,184 between
#: them but the four that the stop took.
RULE = [
    ("operating", 1040.0, [0, 1, 1, 1]),
    ("operating", 1040.0 + 1e-6, [0, 1, 0, 1]),
    ("operating", 1057.0, [0, 0, 1, 0]),
    ("operating", 2180.0, [0, 0, 0, 1]),
    ("calendar", 2180.0, [0, 1, 1, 1]),
    ("calendar", 2180.0 + 1e-6, [0, 1, 0, 1]),
    (None, 2180.0, [0, 1, 1, 1]),
    ("calendar", 2215.0, [0, 0, 1, 0]),
]


@pytest.mark.parametrize("basis, older_than, stops", RULE)
def test_uc113_the_rule_stop_by_stop(basis, older_than, stops):
    rbd = pump(FOR_EVER, older_than, basis, duty=WEEKDAYS.schedule())
    changed, _ = by_quarter(rbd, mc_samples=2, seed=1)
    assert changed.tolist() == stops


@pytest.mark.parametrize("basis", ["operating", "calendar"])
def test_uc113_the_same_rule_on_a_fixed_share(basis):
    # In service 2,180 hours by the next stop, 1,038.1 of them running.
    between = 2180.0 * (SHARE if basis == "operating" else 1.0)
    for older_than, stops in (
        (between, [0, 1, 1, 1]),
        (between + 1.0, [0, 1, 0, 1]),
    ):
        rbd = pump(FOR_EVER, older_than, basis, duty=SHARE)
        for runs in ({}, {"mc_samples": 2, "seed": 1}):
            changed, _ = by_quarter(rbd, **runs)
            np.testing.assert_allclose(changed, stops, atol=1e-9)


@pytest.mark.parametrize(
    "basis, older_than, new, worn",
    [
        # 1,056 running hours to 3 April; with 300 before, 1,356.
        ("operating", 1300.0, [0, 0, 1, 0], [0, 1, 0, 1]),
        # 2,214 hours to it on the calendar, where the 300 count as they
        # are; then 4,368 from one stop to the next but one.
        ("calendar", 2500.0, [0, 0, 1, 0], [0, 1, 0, 1]),
    ],
)
def test_uc113_a_seal_part_worn_at_the_start(basis, older_than, new, worn):
    rbd = pump(FOR_EVER, older_than, basis, duty=WEEKDAYS.schedule())
    for age, stops in ((0.0, new), (300.0, worn)):
        changed, _ = by_quarter(rbd, age=age, mc_samples=2, seed=1)
        assert changed.tolist() == stops


@pytest.mark.parametrize("duty", [SHARE, WEEKDAYS.schedule()], ids=str)
def test_uc113_as_a_plan_saved_and_its_threshold_moved(duty):
    if not isinstance(duty, float):
        duty = WEEKDAYS.schedule()
    task = AtShutdown("stop", older_than=1040.0, basis="operating", cost=5.0)
    plan = UnitPlan(FOR_EVER, "instant", duty=duty, tasks=(task,))
    rbd = RepairableRBD(
        [("in", "seal"), ("seal", "out")],
        {"seal": plan},
        shutdowns={"stop": SATURDAYS},
    )

    def changes(diagram):
        run = diagram.cost(8760.0, mc_samples=2, seed=1)
        return run.mean / 5.0

    assert changes(rbd) == (2.0 if isinstance(duty, float) else 3.0)
    again = RepairableRBD.from_dict(rbd.to_dict())
    assert again.to_dict() == rbd.to_dict()
    assert changes(again) == changes(rbd)
    # The lever is the threshold as given, in running hours.
    (lever,) = [x for x in rbd.levers() if x.name == "preventive.older_than"]
    assert (lever.key, lever.value) == ("seal", 1040.0)
    assert changes(rbd.with_levers({lever: 1057.0})) == 1.0


def test_uc113_what_is_refused():
    shifts = WEEKDAYS.schedule()
    for duty in (SHARE, shifts):
        # With no age to count, running hours say nothing at a stop.
        with pytest.raises(ValueError, match="only the age that a"):
            pump(FOR_EVER, None, "operating", duty=duty)
        with pytest.raises(ValueError, match="got -5.0"):
            pump(FOR_EVER, -5.0, "operating", duty=duty)
    # On the shifts it is simulated; the exact methods say why.
    rbd = pump(FOR_EVER, 1000.0, "operating", duty=shifts)
    with pytest.raises(NotImplementedError, match="at a shutdown, which is"):
        rbd.expected_events(YEAR)
    routes = rbd.analysis_routes()
    assert routes["expected_events"].route == "refused"
    assert routes["availability"].route == "simulated"
