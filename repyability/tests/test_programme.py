"""A mission programme played out (``MissionProgramme.simulate``, UC-153 and
UC-154 of the maintenance README) against numbers worked by hand and by
chains over its last missions; and what it is given, checked.
``test_programme_walked.py`` holds every rule of the loop to a plain walk.
"""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BetaFactor,
    BlockSetting,
    CCFGroup,
    MissionPhase,
    MissionProgramme,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PerfectUnreliability,
    PhasedMission,
    ProgrammeTask,
    RegressionNode,
    RepeatedNode,
    StandbyModel,
)
from repyability.tests import catalogue

E = surv.Exponential.from_params


def in_series(lives):
    """A diagram that needs every one of the components ``lives``."""
    chain = ["s", *lives, "t"]
    return NonRepairableRBD(list(zip(chain, chain[1:])), lives)


def a_flight(length, **lives):
    return PhasedMission([("flight", length, in_series(lives))])


def a_pair(length, a, b):
    """A flight that either of two pumps, both running, gets through."""
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": a, "b": b, "v": PerfectReliability},
    )
    return PhasedMission([("flight", length, rbd)])


def flown(q, out, units, missions):
    """The chance that each of ``missions``, due one after another, is
    flown, where each one flown fails with the chance ``q`` and then puts
    one of ``units`` out for the next ``out`` missions: one is lost when
    all of them are out. Followed on which of the last ``out`` missions
    were flown and failed."""
    chances, found = {(0,) * out: 1.0}, []
    for _ in range(missions):
        after, goes = {}, 0.0
        for last, p in chances.items():
            if sum(last) == units:
                moves = [(0, 1.0)]
            else:
                goes += p
                moves = [(1, q), (0, 1.0 - q)]
            for failed, chance in moves:
                key = (*last, failed)[1:]
                after[key] = after.get(key, 0.0) + p * chance
        chances = after
        found.append(goes)
    return found


def near(result, name, expected, most=4.0):
    """The simulated ``name`` is within ``most`` of its standard errors of
    ``expected``."""
    value, error = getattr(result, name), result.standard_errors[name]
    assert np.all(error > 0.0)
    assert np.all(np.abs(value - expected) <= most * error), (value, expected)


# -- can the fleet meet the demand (UC-153) ----------------------------------


def test_one_aircraft_with_repairs_in_no_time_flies_every_mission():
    programme = MissionProgramme(a_flight(2.0, g=E([0.1])), 1, 6, per=24.0)
    result = programme.simulate(240.0, mc_samples=3000, seed=1)
    assert result.demanded == result.flown == 60
    assert result.flown_share == result.fit_share == 1.0
    assert result.standard_errors["flown_share"] == 0.0
    q = -math.expm1(-0.2)
    near(result, "aborted", 60 * q)
    near(result, "completed_share", 1.0 - q)
    error = result.spares.standard_errors["used"]["g"]
    assert abs(result.spares.used["g"] - 60 * q) <= 4.0 * error


@pytest.mark.parametrize("hours, out", [(1.5, 0), (2.0, 0), (2.5, 1), (9, 2)])
def test_one_aircraft_whose_repairs_cost_it_missions(hours, out):
    # A 2 h flight due every 4 h: back 2 h before the next is due, which
    # repairs of no more than 2 h do not cost it, and of 9 h cost it two.
    programme = MissionProgramme(
        a_flight(2.0, g=E([0.05])), 1, 6, per=24.0, repair_time=float(hours)
    )
    result = programme.simulate(120.0, mc_samples=4000, seed=2)
    q = -math.expm1(-0.1)
    goes = flown(q, out, 1, 30) if out else [1.0] * 30
    expected = sum(goes)
    if out:
        near(result, "flown", expected)
        # A renewal: each cycle flies the missions to a failure, 1 / q of
        # them, and loses ``out``.
        assert flown(q, out, 1, 400)[-1] == pytest.approx(1 / (1 + out * q))
    else:
        assert result.flown == 30.0
    near(result, "completed", expected * (1 - q))
    assert result.not_flown == pytest.approx(30.0 - result.flown)
    # Not ready for the hours of each repair, up to the 120th.
    repairing = sum(
        p * q * min(hours, 120.0 - (4.0 * n + 2.0)) for n, p in enumerate(goes)
    )
    near(result, "fit_share", 1.0 - repairing / 120.0)


@pytest.mark.parametrize("members", [1, 2, 3])
def test_a_fleet_whose_failures_each_take_a_day(members):
    # Six flights a day and 23 h to put a failure right: the aircraft
    # misses the five that follow, and one is lost when all are out.
    programme = MissionProgramme(
        a_flight(1.0, g=E([0.25])), members, 6, per=24.0, repair_time=21.0
    )
    result = programme.simulate([24.0, 240.0], mc_samples=4000, seed=3)
    chances = flown(-math.expm1(-0.25), 5, members, 60)
    if members == 1:
        near(result, "flown", [sum(chances[:6]), sum(chances[6:])])
    near(result.total, "flown", sum(chances))
    near(result.total, "flown_share", np.mean(chances))
    np.testing.assert_allclose(result.flown.sum(), result.total.flown)
    np.testing.assert_array_equal(result.demanded, [6, 54])


def test_two_crews_or_one():
    # Two aircraft land together and both have failed: one crew takes
    # them in turn, and the second misses the next pair of missions.
    life = surv.FixedEventProbability.from_params(1.0)
    given = dict(demand=[0.0, 0.0, 4.0, 4.0], repair_time=2.0)
    mission = a_flight(1.0, g=life)
    for crews, lost in ((None, 0), (2, 0), (1, 1)):
        programme = MissionProgramme(mission, 2, repair_crews=crews, **given)
        result = programme.simulate(24.0, mc_samples=5, seed=0)
        assert result.not_flown == lost
        assert result.aborted == 4 - lost


def test_two_spares_in_at_one_instant_are_fitted_in_the_fleet_s_order():
    # Aircraft 1 lands at 1.0 with its pump worn out, whose spare takes 0.8,
    # and 2 at 1.2 with its valve, whose spare takes 0.6: both are in at 1.8,
    # though rounding has 1.2 + 0.6 just before 1.0 + 0.8. The one crew mends
    # aircraft 1 first, by 11.8, in time for the flight at 12.
    assert 1.2 + 0.6 < 1.0 + 0.8
    worn = surv.Weibull.from_params([10.0, 300.0])
    programme = MissionProgramme(
        a_flight(1.0, pump=worn, valve=worn),
        {1: {"pump": 9.9}, 2: {"valve": 9.9}},
        [0.0, 0.2, 12.0],
        repair_time={"pump": 10.0, "valve": 20.0},
        repair_crews=1,
        lead_time={"pump": 0.8, "valve": 0.6},
    )
    result = programme.simulate(24.0, mc_samples=2, seed=0)
    assert (result.flown, result.aborted) == (3.0, 2.0)


def test_turnaround_alone():
    # Two aircraft, a 2 h flight every hour: both are back in turn only
    # with no turnaround, and with an hour's one flight in three is lost.
    mission = a_flight(2.0, g=E([1e-9]))
    demand = [float(t) for t in range(24)]
    for hours, share in ((0.0, 1.0), (1.0, 2 / 3), (2.0, 0.5)):
        programme = MissionProgramme(mission, 2, demand, turnaround=hours)
        result = programme.simulate(24.0, mc_samples=5, seed=0)
        assert result.flown_share == pytest.approx(share)
        # The last one's turnaround ends past the day.
        spent = result.flown * hours - (hours if hours < 2.0 else 0.0)
        assert result.fit_share == pytest.approx(1.0 - spent / 48.0, abs=0.05)


def test_waiting_for_spares_with_aircraft_enough():
    # With aircraft to spare each flight is flown, so each uses a pump
    # with the same chance, and those on order are what the flights
    # landed in the last 48 h have used: binomial. The mean number the
    # fleet waits for is that beyond the stock.
    q = -math.expm1(-0.25)
    programme = MissionProgramme(
        a_flight(1.0, pump=E([0.25])), 40, 6, per=24.0, lead_time=48.0
    )
    chances = [
        math.comb(12, k) * q**k * (1 - q) ** (12 - k) for k in range(13)
    ]
    for stock in (0, 2, 4):
        held = MissionProgramme(
            programme.mission,
            40,
            6,
            per=24.0,
            lead_time=48.0,
            stock={"pump": stock},
        )
        result = held.simulate([72.0, 720.0], mc_samples=600, seed=4)
        assert result.total.not_flown == 0.0
        expected = sum((k - stock) * chances[k] for k in range(stock, 13))
        error = result.standard_errors["backorders"]["pump"][1]
        found = result.backorders["pump"][1]
        assert abs(found - expected) <= 4.0 * error
        # One pump to an aircraft, so this many are waiting.
        assert result.waiting_share[1] == pytest.approx(found / 40)
        # A pump is on the shelf if fewer were taken by the eleven before.
        on_shelf = sum(
            math.comb(11, k) * q**k * (1 - q) ** (11 - k) for k in range(stock)
        )
        error = result.standard_errors["fill_rates"]["pump"][1]
        found = result.fill_rates["pump"][1]
        assert abs(found - on_shelf) <= 4.0 * error + 1e-12


def test_no_stock_and_no_resupply():
    # Each of three aircraft flies until its pump fails: missions 1 to 12,
    # one a day, are flown while fewer than three have.
    q = -math.expm1(-0.2)
    programme = MissionProgramme(
        a_flight(2.0, pump=E([0.1])), 3, 1, per=24.0, lead_time=math.inf
    )
    result = programme.simulate(24.0 * 12, mc_samples=6000, seed=5)
    expected = sum(
        math.comb(n, k) * q**k * (1 - q) ** (n - k)
        for n in range(12)
        for k in range(min(3, n + 1))
    )
    near(result, "flown", expected)
    assert result.fill_rates["pump"] == 0.0
    # One spare is one more to lose.
    spare = MissionProgramme(
        programme.mission,
        3,
        1,
        per=24.0,
        lead_time=math.inf,
        stock={"pump": 1},
    )
    result = spare.simulate(24.0 * 12, mc_samples=6000, seed=5)
    expected = sum(
        math.comb(n, k) * q**k * (1 - q) ** (n - k)
        for n in range(12)
        for k in range(min(4, n + 1))
    )
    near(result, "flown", expected)


# -- tasks and checks (UC-154) -----------------------------------------------


def aborts(a, b, every, missions):
    """The chance that each of ``missions`` with a pair fails, both pumps
    new: ``a`` and ``b`` are their chances of failing in one, ``b``'s
    unseen until a check after every ``every`` missions, or one that
    fails."""
    hidden, found = 0.0, []
    for n in range(1, missions + 1):
        fails = (1 - hidden) * a * b + hidden * a
        found.append(fails)
        hidden = (1 - hidden) * (1 - a) * b + hidden * (1 - a)
        if every and n % every == 0:
            hidden = 0.0
    return found


@pytest.mark.parametrize("every", [1, 4, None])
def test_a_check_finds_the_backup_before_it_is_needed(every):
    a, b = 0.1, 0.2
    mission = a_pair(1.0, E([-math.log1p(-a)]), E([-math.log1p(-b)]))
    tasks = []
    if every:
        tasks = [ProgrammeTask("check", every, "missions", checks=["b"])]
    programme = MissionProgramme(
        mission, 2, 4, per=24.0, hidden=["b"], tasks=tasks
    )
    result = programme.simulate(240.0, mc_samples=4000, seed=6)
    # Forty missions over two aircraft, twenty each.
    expected = 2 * sum(aborts(a, b, every, 20))
    near(result, "aborted", expected)
    if every == 1:
        assert expected == pytest.approx(40 * a * b)


def test_a_check_takes_time_and_costs_missions():
    # A check of 5 h after every third flight costs the one after it: of
    # each four due, three are flown.
    mission = a_flight(1.0, pump=E([1e-9]))
    check = ProgrammeTask(
        "check", 3, "missions", duration=5.0, checks=["pump"]
    )
    programme = MissionProgramme(
        mission, 1, 6, per=24.0, tasks=[check], hidden=["pump"]
    )
    result = programme.simulate(480.0, mc_samples=4, seed=0)
    assert result.demanded == 120 and result.flown == 90
    # Thirty checks of 5 h.
    assert result.fit_share == pytest.approx(1.0 - 30 * 5.0 / 480.0)


@pytest.mark.parametrize("before", [True, False])
def test_a_check_between_flights_finds_a_pump_dead_on_arrival(before):
    # Two pumps in five are dead on arrival, which does not show. The pump
    # is checked after the flight of each day, at 4, and again on the
    # calendar: before the flight, at 0, or after it, at 10. That one finds
    # a dead pump that has not flown, and the next may be dead as well.
    dead, q = 0.4, -math.expm1(-0.1)
    after = ProgrammeTask("after each", 1, "missions", checks=["pump"])
    daily = ProgrammeTask(
        "daily",
        24.0,
        "calendar",
        checks=["pump"],
        since=24.0 if before else 14,
    )
    mission = a_flight(2.0, pump=E([0.05], f0=dead))
    programme = MissionProgramme(
        mission, 1, [2.0], per=24.0, hidden=["pump"], tasks=[after, daily]
    )
    new, used, failed = 1.0, 0.0, 0.0  # New: not flown, and not checked.
    for _ in range(10):
        if before:
            used, new = used + dead * new, dead * new
        fails = new * (dead + (1.0 - dead) * q) + (1.0 - new) * q
        used, new, failed = used + fails, fails, failed + fails
        if not before:
            used, new = used + dead * new, dead * new
    result = programme.simulate(240.0, mc_samples=10_000, seed=3)
    near(result, "aborted", failed)
    error = result.spares.standard_errors["used"]["pump"]
    assert abs(result.spares.used["pump"] - used) <= 4.0 * error


def test_a_pump_that_has_passed_a_check_is_new_no_longer():
    # Checked before its first flight, whose first phase guarantees it, it
    # was not dead on arrival (one that was is replaced, and spared): what
    # it has left to live is no longer for that.
    rbd = in_series({"pump": E([1 / 30], f0=0.4)})
    mission = PhasedMission.from_diagram(
        rbd,
        [
            MissionPhase("out", 10.0, blocks={"pump": "guaranteed"}),
            MissionPhase("back", 10.0),
        ],
    )
    check = ProgrammeTask(
        "check", 1000.0, "calendar", checks=["pump"], since=999.0
    )
    programme = MissionProgramme(
        mission, 1, [2.0], hidden=["pump"], tasks=[check]
    )
    result = programme.simulate(30.0, mc_samples=20_000, seed=1)
    near(result, "completed", math.exp(-1 / 3))


def test_a_spare_looked_at_after_a_failed_flight_is_new_no_longer():
    # The spare is on a life in the work that four in ten are dead on arrival
    # by, and on another before it, by which none is. A flight fails with its
    # valve on the way out, before there is a use for the spare. Seen to work
    # then, it is not dead on arrival when the pump next fails in the work.
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": E([0.2]), "b": E([1e-12]), "v": E([0.2])},
    )
    sure = {"a": "guaranteed", "v": "guaranteed"}
    work = BlockSetting(state="standby", model=E([1e-12], f0=0.4))
    phases = [
        MissionPhase("out", 2.0, {"a": "guaranteed"}, demands={"b": 0}),
        MissionPhase("there", 1.0, {**sure, "b": "standby"}, demands={"b": 1}),
        MissionPhase(
            "work", 2.0, {"v": "guaranteed", "b": work}, demands={"b": 1}
        ),
    ]
    mission = PhasedMission.from_diagram(rbd, phases)
    programme = MissionProgramme(mission, 1, 1, per=24.0)
    result = programme.simulate(240.0, mc_samples=4000, seed=6)
    fails = -math.expm1(-0.4)  # The valve's on the way out, or the pump's.
    called_on = (1 - fails) * fails
    new, dead = 1.0, 0.0
    for _ in range(10):
        dead += called_on * 0.4 * new
        # It stays new unless it is looked at, or takes over.
        new *= 1 - fails - called_on * 0.6
    error = result.spares.standard_errors["used"]["b"]
    assert abs(result.spares.used["b"] - dead) <= 4.0 * error


def test_a_chance_of_failing_is_taken_afresh_in_each_mission():
    # The backup, which fails three times in ten, is called on if the pump
    # fails on the way out. If it is not, the next phase is the first to run
    # it and guarantees it, in every mission.
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": E([0.05]), "b": surv.FixedEventProbability.from_params(0.3)},
    )
    mission = PhasedMission.from_diagram(
        pair,
        [
            MissionPhase("out", 10.0, blocks={"b": "standby"}),
            MissionPhase("there", 6.0, blocks={"b": "guaranteed"}),
            MissionPhase("back", 12.0),
        ],
    )
    programme = MissionProgramme(mission, 1, 1, per=48.0)
    result = programme.simulate(480.0, mc_samples=4000, seed=1)
    near(result, "completed_share", 1.0 + 0.3 * math.expm1(-0.5))


def spared(*phases, spare, **given):
    """The programme of a mission of ``phases`` a day, flown on a pump that
    fails once in 10 hours and a ``spare`` for it."""
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": E([0.1]), "b": spare},
    )
    mission = PhasedMission.from_diagram(rbd, list(phases))
    return MissionProgramme(mission, 1, 1, per=24.0, **given)


@pytest.mark.parametrize("checks", [[], ["b"]])
def test_a_spare_s_chance_of_failing_is_as_it_is_called_on(checks):
    # One that nothing calls on has not failed, whatever its chance, and a
    # check on the ground finds nothing: in each flight the pump fails with
    # q, and then the spare with 0.3.
    chance = surv.FixedEventProbability.from_params(0.3)
    flight = MissionPhase("flight", 2.0, blocks={"b": "standby"})
    look = ProgrammeTask("look", 1, "missions", checks=checks)
    programme = spared(flight, spare=chance, tasks=[look])
    result = programme.simulate(960.0, seed=4)
    expected = 40 * -math.expm1(-0.2) * 0.3
    near(result, "aborted", expected)
    error = result.spares.standard_errors["used"]["b"]
    assert abs(result.spares.used["b"] - expected) <= 4.0 * error


def test_a_spare_is_dead_on_arrival_as_the_phase_that_calls_on_it_has_it():
    # Half of the spares are dead on arrival on their own model, but none on
    # that of the way back, the first to call on them: it fails if the spare
    # does in what is left of its 2 hours when the pump has.
    rate, idle = 0.05, {"state": "standby"}
    programme = spared(
        MissionPhase("out", 2.0, blocks={"a": "guaranteed", "b": "standby"}),
        MissionPhase(
            "back", 2.0, blocks={"b": BlockSetting(model=E([rate]), **idle)}
        ),
        spare=E([rate], f0=0.5),
    )
    result = programme.simulate(960.0, mc_samples=4000, seed=5)
    fails = -math.expm1(-0.2)
    covers = 0.1 * (math.expm1(-0.1) + fails) / (0.1 - rate)
    near(result, "aborted", 40 * (fails - covers))


def test_a_flight_that_fails_has_a_dead_spare_found():
    # A flight fails when its valve does on the way out, before there is a
    # use for the spare, and nothing calls on that. Four spares in ten are
    # dead on arrival: one is found once a flight has failed and the aircraft
    # is looked over, and it is followed by a new one.
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": E([1e-12]), "b": E([1e-12], f0=0.4), "v": E([0.1])},
    )
    out = MissionPhase("out", 2.0, demands={"b": 0})
    work = MissionPhase(
        "work", 1.0, {"b": "standby", "v": "guaranteed"}, demands={"b": 5}
    )
    mission = PhasedMission.from_diagram(rbd, [out, work])
    programme = MissionProgramme(mission, 1, 1, per=24.0)
    result = programme.simulate([144.0, 960.0], mc_samples=4000, seed=6)
    fails = -math.expm1(-0.2)
    new, used = 1.0, np.zeros(40)
    for n in range(40):
        # Looked at, one that is not dead is new no longer.
        used[n], new = fails * new * 0.4, new * (1 - fails * 0.6)
    used = np.array([used[:6].sum(), used[6:].sum()])
    error = result.spares.standard_errors["used"]["b"]
    assert np.all(abs(result.spares.used["b"] - used) <= 4.0 * error)


def test_a_service_on_the_calendar_or_by_hours():
    # A day's service every 10 days grounds the aircraft on that day.
    mission = a_flight(2.0, pump=E([1e-9]))
    service = ProgrammeTask("service", 240.0, "calendar", duration=24.0)
    programme = MissionProgramme(mission, 1, 4, per=24.0, tasks=[service])
    result = programme.simulate(720.0, mc_samples=4, seed=0)
    assert result.not_flown == 8  # Those of days 11 and 21.
    # The same by hours flown: due after every 40 h, 20 flights.
    by_hours = ProgrammeTask("service", 40.0, "operating", duration=24.0)
    programme = MissionProgramme(mission, 1, 4, per=24.0, tasks=[by_hours])
    result = programme.simulate(720.0, mc_samples=4, seed=0)
    # It lands from every twentieth 4 h before the next is due, so a day's
    # service costs the four of the next 20 h: 20 flown of 24 due.
    assert result.flown == 120 * 20 / 24


def test_a_task_due_as_the_aircraft_lands_is_done_at_that_landing():
    # Each day's flight leaves at 22:00 and lands at midnight, when the pump
    # is due for its change: the aircraft is away till then, so the change is
    # its landing's, and counts with the flight, on the day before.
    change = ProgrammeTask("pump", 24.0, "calendar", replaces=["pump"])
    programme = MissionProgramme(
        a_flight(2.0, pump=E([1e-9])), 1, [22.0], per=24.0, tasks=[change]
    )
    ends = [24.0, 48.0, 60.0]
    played = programme.simulate(ends, mc_samples=2, seed=0).spares
    assert played.planned["pump"].tolist() == [1, 1, 0]
    counted = programme.spares_demand(ends)
    np.testing.assert_allclose(counted.planned["pump"], [1, 1, 0], atol=1e-6)


def test_replacing_a_part_that_wears_out_before_it_fails():
    # A pump good for 10 flights and no more, replaced every 10, never
    # fails; every 11, it always does.
    life = surv.Weibull.from_params([1.0, 60.0], gamma=9.5)
    for every, fails in ((10, 0.0), (11, 1.0)):
        task = ProgrammeTask("pump", every, "missions", replaces=["pump"])
        programme = MissionProgramme(
            a_flight(1.0, pump=life), 1, 1, per=24.0, tasks=[task]
        )
        result = programme.simulate(24.0 * 110, mc_samples=20, seed=0)
        assert result.aborted == (0 if every == 10 else 10)
        assert result.spares.failures["pump"] == 10 * fails
        assert result.spares.planned["pump"] == (11 if every == 10 else 0)


# -- the state it starts in --------------------------------------------------


def test_ages_are_carried_in():
    # Units 90 h into a life that ends by 100 h last five more 2 h flights
    # at most; new ones the whole programme.
    life = surv.Uniform.from_params([99.0, 100.0])
    mission = a_flight(2.0, pump=life)
    old = MissionProgramme(mission, {"a": {"pump": 90.0}}, 1, per=24.0)
    result = old.simulate(240.0, mc_samples=50, seed=0)
    assert result.spares.used["pump"] == 1.0
    assert old.spares_demand(240.0).used["pump"] == pytest.approx(1.0)
    new = MissionProgramme(mission, 1, 1, per=24.0)
    assert new.simulate(240.0, mc_samples=50, seed=0).aborted == 0.0


def test_a_member_that_starts_failed_is_repaired_first():
    mission = a_flight(2.0, pump=E([1e-9]))
    failed = {"a": {"pump": NodeState(age=10.0, alive=False)}, "b": {}}
    programme = MissionProgramme(
        mission, failed, [0.0, 0.0, 6.0, 6.0], repair_time=5.0
    )
    result = programme.simulate(24.0, mc_samples=4, seed=0)
    assert result.not_flown == 1  # At 0 there is one to fly the two.
    assert result.spares.failures["pump"] == 1.0
    assert result.fit_share == pytest.approx(1.0 - 5.0 / 48.0)


# -- how it is given and what it gives ---------------------------------------


def test_the_same_seed_is_the_same_programmes():
    programme = MissionProgramme(
        a_flight(2.0, pump=E([0.05])), 2, 6, per=24.0, repair_time=E([0.1])
    )
    one, two = (programme.simulate(96.0, mc_samples=50, seed=7) for _ in "ab")
    assert one.flown == two.flown and one.fit_share == two.fit_share
    # More programmes hold the first ones: their totals add up.
    more = programme.simulate(96.0, mc_samples=1500, seed=7)
    most = programme.simulate(96.0, mc_samples=1030, seed=7)
    assert more.flown != most.flown
    other = programme.simulate(96.0, mc_samples=50, seed=8)
    assert other.fit_share != one.fit_share


def test_periods_and_shapes():
    programme = MissionProgramme(
        a_flight(2.0, pump=E([0.05])), 2, 6, per=24.0, lead_time=30.0
    )
    result = programme.simulate(width=24.0, count=3, seed=1, mc_samples=40)
    np.testing.assert_array_equal(result.ends, [24.0, 48.0, 72.0])
    assert result.flown.shape == (3,)
    assert result.flown_percentiles.shape == (3, 2)
    assert result.spares.percentiles["pump"].shape == (3, 2)
    assert result.total.demanded == 18 and result.total.total is None
    assert result.spares.total is not None
    assert result.total.spares.used["pump"] == pytest.approx(
        result.spares.used["pump"].sum()
    )
    alone = programme.simulate(72.0, seed=1, mc_samples=40)
    assert alone.flown == result.total.flown
    assert alone.total is None and alone.spares.total is None
    listed = programme.simulate([72.0], seed=1, mc_samples=40)
    assert listed.flown.tolist() == [alone.flown]
    assert "of 18 missions" in repr(result) == repr(result)


def test_times_given_as_a_list_or_a_rate():
    mission = a_flight(1.0, pump=E([0.05]))
    rate = MissionProgramme(mission, 2, 3, per=24.0)
    daily = MissionProgramme(mission, 2, [16.0, 0.0, 8.0], per=24.0)
    times = [24.0 * day + t for day in range(4) for t in (0.0, 8.0, 16.0)]
    once = MissionProgramme(mission, 2, times)
    assert rate.demand == daily.demand == (0.0, 8.0, 16.0)
    found = [
        p.simulate(96.0, seed=3, mc_samples=30) for p in (rate, daily, once)
    ]
    assert found[0].completed == found[1].completed == found[2].completed
    # Past the last time given nothing more is due.
    assert once.simulate(960.0, seed=3, mc_samples=2).demanded == 12


def test_the_unit_is_the_models():
    life = surv.Exponential.from_params([0.05])
    life.unit = "hours"
    programme = MissionProgramme(a_flight(1.0, pump=life), 2, 3, per=24.0)
    assert programme.unit == "hours"
    result = programme.simulate([24.0, 48.0], seed=0, mc_samples=5)
    for found in (result, result.total, result.spares, result.total.spares):
        assert found.model_unit == "hours"
    assert programme.spares_demand(24.0).model_unit == "hours"
    with pytest.warns(UserWarning, match="different units"):
        days = surv.Exponential.from_params([0.05])
        days.unit = "days"
        MissionProgramme(
            a_flight(1.0, pump=life), 2, 3, per=24.0, repair_time=days
        )


# -- what is refused ---------------------------------------------------------

PUMP = a_flight(2.0, pump=E([0.1]))


@pytest.mark.parametrize(
    "given, message",
    [
        ({"fleet": 0}, "fleet must be a whole number"),
        ({"fleet": {}}, "at least one member"),
        ({"fleet": {"a": {"wing": 1.0}}}, "'wing'"),
        ({"fleet": {"a": {"pump": -1.0}}}, "pump"),
        ({"demand": 0}, "demand must be a whole number"),
        ({"demand": 3, "per": None}, "give the period's length, per="),
        ({"demand": [1.0, 24.0]}, "before per, 24"),
        ({"demand": [-1.0]}, "finite numbers from 0"),
        ({"demand": []}, "their times"),
        ({"per": 0.0}, "per must be"),
        ({"turnaround": -1.0}, "turnaround must be a finite number"),
        ({"turnaround": math.inf}, "turnaround must be a finite number"),
        ({"repair_time": -1.0}, "repair_time must be a finite time"),
        ({"repair_time": {"wing": 1.0}}, "repair_time names 'wing'"),
        ({"hidden": ["wing"]}, "hidden names 'wing'"),
        ({"repair_crews": 0}, "repair_crews must be a whole number"),
        ({"parts": {"wing": "x"}}, "'wing'"),
        ({"lead_time": {"wing": 1.0}}, "lead_time names 'wing'"),
        ({"lead_time": -1.0}, "lead_time of part 'pump'"),
        ({"stock": {"pump": 1}}, "has no lead time"),
        ({"stock": {"wing": 1}}, "'wing'"),
        ({"stock": {"pump": -1}, "lead_time": 1.0}, "stock"),
        ({"stock": {"pump": 1.5}, "lead_time": 1.0}, "stock"),
        (
            {"tasks": [ProgrammeTask("t", 1.0, "operating")]},
            "less than a mission's 2",
        ),
        (
            {"tasks": [ProgrammeTask("t", 1, "missions", checks=["pump"])]},
            "find nothing: name it in hidden",
        ),
        (
            {"tasks": [ProgrammeTask("t", 9, "missions", replaces=["wing"])]},
            "names 'wing'",
        ),
        (
            {"tasks": [ProgrammeTask("t", 9, "missions")] * 2},
            "Two tasks are named 't'",
        ),
        (
            {"tasks": [ProgrammeTask("t", 9, "missions", since={"x": 1})]},
            "'x', which is not a member",
        ),
    ],
)
def test_what_is_out_of_range_is_named(given, message):
    given = {"fleet": 2, "demand": 3, "per": 24.0, **given}
    with pytest.raises(ValueError, match=message):
        MissionProgramme(PUMP, **given)


@pytest.mark.parametrize(
    "given, message",
    [
        ({"mission": PUMP.phases[0].rbd}, "mission must be a PhasedMission"),
        ({"repair_time": "long"}, "repair_time must be a time"),
        ({"repair_time": surv.Weibull}, "Weibull"),
        ({"hidden": "pump"}, "hidden must be a list"),
        ({"tasks": ["service"]}, "tasks must be a list of ProgrammeTask"),
        ({"demand": "daily"}, "demand"),
    ],
)
def test_what_is_of_the_wrong_kind_is_named(given, message):
    given = {"mission": PUMP, "fleet": 2, "demand": 3, "per": 24.0, **given}
    with pytest.raises(TypeError, match=message):
        MissionProgramme(**given)


@pytest.mark.parametrize(
    "given, error, message",
    [
        ({"interval": 0.0}, ValueError, "Task 't': interval must be"),
        ({"interval": math.inf}, ValueError, "Task 't': interval must be"),
        ({"interval": 1.5}, ValueError, "interval must be a whole number"),
        ({"basis": "flights"}, ValueError, "Task 't': basis must be"),
        ({"duration": -1.0}, ValueError, "Task 't': duration must be"),
        ({"duration": None}, TypeError, "Task 't': duration must be"),
        ({"replaces": "pump"}, TypeError, "Task 't': replaces must be"),
        ({"since": -1.0}, ValueError, "since must be a finite number"),
        ({"since": {"a": "x"}}, ValueError, "since of member 'a' must be"),
        ({"name": ["t"]}, TypeError, "name"),
        (
            {"replaces": ["a"], "checks": ["b"]},
            ValueError,
            "give two tasks, one for each",
        ),
        (
            {"replaces": ["a"], "since": 2.0},
            ValueError,
            "which its age says",
        ),
    ],
)
def test_a_task_says_what_is_wrong_with_it(given, error, message):
    given = {"name": "t", "interval": 2, "basis": "missions", **given}
    with pytest.raises(error, match=message):
        ProgrammeTask(**given)


def test_missions_a_programme_does_not_take():
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": E([0.1]), "b": E([0.1]), "v": PerfectReliability},
    )
    repaired = PhasedMission(
        [("flight", 2.0, rbd)], repairability={"a": E([1.0])}
    )
    with pytest.raises(ValueError, match="repairs its members on the ground"):
        MissionProgramme(repaired, 1, 1, per=24.0)
    grouped = PhasedMission(
        [("flight", 2.0, rbd)],
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    )
    with pytest.raises(ValueError, match="common-cause groups"):
        MissionProgramme(grouped, 1, 1, per=24.0)
    chance = surv.FixedEventProbability.from_params(0.1)
    inner = in_series({"x": E([0.1]), "y": RepeatedNode(chance, 2, "series")})
    for made in (inner, RepeatedNode(chance, 2, "parallel")):
        mission = a_flight(2.0, a=E([0.1]), b=made)
        with pytest.raises(ValueError, match="component 'b' is made of part"):
            MissionProgramme(mission, 1, 1, per=24.0)
    never = PhasedMission(
        [("flight", 2.0, in_series({"a": PerfectUnreliability}))]
    )
    with pytest.raises(ValueError, match="never works"):
        MissionProgramme(never, 1, 1, per=24.0)
    instant = PhasedMission(
        [
            (
                "start",
                0.0,
                in_series({"a": surv.FixedEventProbability.from_params(0.1)}),
            )
        ]
    )
    with pytest.raises(ValueError, match="no duration"):
        MissionProgramme(instant, 1, 1, per=24.0)


def test_a_life_that_may_never_end_is_no_trouble_at_any_age():
    # Most of these never fail, so the median life is infinite.
    life = surv.Weibull.from_params([20.0, 2.0], lfp_p=0.3)
    programme = MissionProgramme(
        a_flight(2.0, pump=life), {"a": {"pump": 6.0}}, 1, per=24.0
    )
    exact = programme.spares_demand(240.0).used["pump"]
    result = programme.simulate(240.0, mc_samples=4000, seed=9)
    error = result.spares.standard_errors["used"]["pump"]
    assert abs(result.spares.used["pump"] - exact) <= 4.0 * error


def lives_of_every_kind():
    """Each kind of life a component can have that is drawn its own way."""
    wears, steady = surv.Weibull.from_params([30.0, 2.0]), E([1 / 25])
    modes = [[10.0, 1.0], [40.0, 3.0]]
    parallel = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    hard, loads = catalogue.weibull_aft(), [[1.0], [2.0]]
    steps = surv.StepSchedule.from_changepoints([0.0, 12.0], loads)
    return {
        "mixture": surv.MixtureModel.from_params(
            surv.Weibull, modes, [0.3, 0.7]
        ),
        "diagram": NonRepairableRBD(parallel, {"a": wears, "b": steady}),
        "standby": StandbyModel([wears, wears]),
        "copies": RepeatedNode(wears, 2, "parallel"),
        "offset": surv.Weibull.from_params([20.0, 2.0], gamma=5.0),
        "dead on arrival": surv.Weibull.from_params([20.0, 2.0], f0=0.1),
        "hazard ratio": surv.Weibull.from_params([20.0, 2.0], hr=1.5),
        "one length": surv.ExactEventTime.from_params(21.0),
        "regression": RegressionNode(hard, covariates=[2.0]),
        "regression along steps": RegressionNode(hard, schedule=steps),
    }


@pytest.mark.parametrize("age", [0.0, 9.0])
@pytest.mark.parametrize("kind", lives_of_every_kind())
def test_every_kind_of_life_is_drawn_as_it_is(kind, age):
    # One flight a day, so each is flown, and the parts used are known.
    programme = MissionProgramme(
        a_flight(4.0, a=lives_of_every_kind()[kind]),
        {"m": {"a": age}},
        1,
        per=24.0,
    )
    exact = programme.spares_demand(192.0).used["a"]
    spares = programme.simulate(192.0, mc_samples=8000, seed=11).spares
    error = spares.standard_errors["used"]["a"]
    assert abs(spares.used["a"] - exact) <= 4.0 * error


def test_a_spare_on_standby_takes_over_and_is_found_when_called_on():
    # The spare starts with the chance 0.8 when the main pump fails: a
    # flight fails with 0.2 a (cold, it cannot fail before), or once both
    # have.
    a = E([0.2])
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {
            "a": a,
            "b": surv.Weibull.from_params([1e9, 9.0]),
            "v": PerfectReliability,
        },
    )
    spare = BlockSetting(state="standby", start_probability=0.8)
    mission = PhasedMission.from_diagram(
        rbd, [MissionPhase("flight", 1.0, blocks={"b": spare})]
    )
    programme = MissionProgramme(mission, 1, 4, per=24.0)
    result = programme.simulate(240.0, mc_samples=4000, seed=10)
    q = -math.expm1(-0.2)
    near(result, "aborted", 40 * q * 0.2)
    error = result.spares.standard_errors["used"]
    assert abs(result.spares.used["a"] - 40 * q) <= 4.0 * error["a"]
    assert abs(result.spares.used["b"] - 40 * q * 0.2) <= 4.0 * error["b"]
