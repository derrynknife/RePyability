"""A campaign's exact values (#628, UC-77 of the maintenance README): the
completion where nothing is swapped, and the failures, states and stock a
place at a time, against closed forms, ``PhasedMission``, the use case's
hand-worked numbers and a simulation written out here."""

import json
import re

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BlockSetting,
    Campaign,
    Leg,
    MissionPhase,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RegressionNode,
)
from repyability.rbd import _campaign_exact
from repyability.tests import catalogue
from repyability.tests.test_campaign import (
    AGES,
    ENGINE,
    GENERATOR,
    MODELS,
    NAV,
    fleet,
    legs,
    missions,
)

#: The flying hours at each leg's end, and when the nav unit is last
#: needed in it (the end of its last cruise or task).
ENDS = np.array([18.0, 198.0, 216.0])
NAV_ENDS = np.array([17.7, 197.2, 215.7])


def left(model, age, t):
    """``R(age + t) / R(age)``."""
    return np.ravel(model.sf(age + np.asarray(t)) / model.sf(age))


def by_hand(ages):
    """UC-77's closed form: an aircraft of ``ages`` gets through the legs
    with both engines and a generator working at each leg's end, and the
    nav unit at the end of its last cruise or task."""
    age = {node: ages.get(node, 0.0) for node in MODELS}
    generators = 1.0 - (1.0 - left(GENERATOR, age["g1"], ENDS)) * (
        1.0 - left(GENERATOR, age["g2"], ENDS)
    )
    return (
        left(ENGINE, age["e1"], ENDS)
        * left(ENGINE, age["e2"], ENDS)
        * generators
        * left(NAV, age["nav"], NAV_ENDS)
    )


# -- completion --------------------------------------------------------


def test_the_completion_is_the_closed_form_from_the_ages():
    done = fleet().completion()
    assert done.method == "exact"
    assert done.legs == ("ferry out", "deployed", "ferry home")
    every = np.ones(3)
    for member, ages in AGES.items():
        hand = by_hand(ages)
        np.testing.assert_allclose(done.through[member], hand, rtol=1e-12)
        # Each leg needs all that the legs before it did.
        np.testing.assert_allclose(done.leg[member], hand, rtol=1e-12)
        every *= hand
    np.testing.assert_allclose(done.every_through, every, rtol=1e-12)
    np.testing.assert_allclose(done.every_leg, every, rtol=1e-12)
    assert done.campaign == {m: done.through[m][-1] for m in AGES}
    # The use case's table.
    np.testing.assert_allclose(
        [done.through[m] for m in "ABC"],
        [
            [0.981605, 0.745656, 0.720337],
            [0.979448, 0.725756, 0.699315],
            [0.990385, 0.799732, 0.776379],
        ],
        atol=5e-7,
    )
    np.testing.assert_allclose(
        done.every_through, [0.952187, 0.432786, 0.391095], atol=5e-7
    )
    assert "0.391095" in repr(done)


def every_phase(models=MODELS):
    """Every phase of every flight of the campaign as the phases of one
    mission, and the phases in each leg."""
    ferry, sortie = missions()
    phases, counts = [], []
    for leg, mission, flown in (
        ("ferry out", ferry, 3),
        ("deployed", sortie, 60),
        ("ferry home", ferry, 3),
    ):
        counts.append(flown * len(mission))
        for k in range(flown):
            for name, hours, rbd in mission:
                given = rbd._init_args
                written = NonRepairableRBD(
                    given["edges"],
                    {n: models[n] for n in given["reliabilities"]},
                )
                phases.append(((leg, k, name), hours, written))
    return phases, counts


def through(phases, counts):
    failing = list(
        PhasedMission(phases).phase_failure_probabilities().values()
    )
    ends = np.cumsum(counts)
    return 1.0 - np.array([sum(failing[:end]) for end in ends])


def test_the_completion_is_the_mission_of_every_phase_of_every_flight():
    # From new: the 198 phases as PhasedMission takes them today.
    done = Campaign(legs(), {"new": {}}).completion()
    np.testing.assert_allclose(
        done.through["new"], through(*every_phase()), rtol=1e-12
    )
    assert done.through["new"][-1] == pytest.approx(0.7763788003873, 1e-12)
    # From the ages: the same mission with each life from its age.
    aged = {
        node: _campaign_exact.FromAge(model, AGES["A"].get(node, 0.0))
        for node, model in MODELS.items()
    }
    done = fleet(members=["A"]).completion()
    np.testing.assert_allclose(
        done.through["A"], through(*every_phase(aged)), rtol=1e-12
    )


def test_a_leg_s_own_completion_takes_no_account_of_the_legs_before():
    a, b = surv.Weibull.from_params([300.0, 2.0]), ENGINE
    series = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": a, "b": b}
    )
    only_b = NonRepairableRBD([("s", "b"), ("b", "t")], {"b": b})
    campaign = Campaign(
        [
            Leg("both", series, duration=100.0),
            Leg("b alone", only_b, duration=400.0, duty=0.5),
            Leg("both again", PhasedMission([("run", 10.0, series)]), count=4),
        ],
        {"x": {"a": 50.0, "b": 700.0}},
    )
    done = campaign.completion()
    ra = lambda t: left(a, 50.0, t)[0]  # noqa: E731
    rb = lambda t: left(b, 700.0, t)[0]  # noqa: E731
    np.testing.assert_allclose(
        done.leg["x"], [ra(100) * rb(100), rb(300), ra(340) * rb(340)], 1e-12
    )
    np.testing.assert_allclose(
        done.through["x"],
        [ra(100) * rb(100), ra(100) * rb(300), ra(340) * rb(340)],
        1e-12,
    )


def test_a_leg_of_one_mission_is_the_mission_and_a_period_the_diagram():
    ferry, sortie = missions()
    mission = PhasedMission(sortie)
    done = Campaign([Leg("one", mission)], {"new": {}}).completion()
    assert done.through["new"][0] == pytest.approx(
        mission.reliability(), 1e-13
    )
    ferry_rbd = ferry[1][2]
    ages = AGES["A"]
    season = Campaign(
        [Leg("season", ferry_rbd, duration=400.0, duty=0.3)], {"A": ages}
    ).completion()
    state = {node: NodeState(age=age) for node, age in ages.items()}
    assert season.leg["A"][0] == pytest.approx(
        float(ferry_rbd.sf_given_state(120.0, state)), 1e-12
    )
    new = Campaign(
        [Leg("season", ferry_rbd, duration=400.0, duty=0.3)], {"new": {}}
    ).completion()
    assert new.leg["new"][0] == pytest.approx(
        float(ferry_rbd.sf(120.0)), 1e-12
    )


def test_a_leg_flies_a_mission_as_it_is_or_refuses_it():
    # Every kind of mission drawn as one diagram: a campaign that flies it
    # once completes with its reliability, or the leg does not take it.
    pair = NonRepairableRBD(
        [("s", "g1"), ("s", "g2"), ("g1", "v"), ("g2", "v"), ("v", "t")],
        {"g1": GENERATOR, "g2": ENGINE, "v": PerfectReliability},
        k={"v": 1},
    )
    kinds = {
        **catalogue.mission_kinds(),
        "votes": PhasedMission.from_diagram(
            pair,
            [
                MissionPhase("up", 50.0, k={"v": 2}),
                MissionPhase("on", 70.0, blocks={"g2": "not_needed"}),
                MissionPhase("down", 30.0),
            ],
        ),
    }
    taken = {}
    for kind, mission in kinds.items():
        try:
            leg = Leg("one", mission)
        except ValueError:
            continue
        done = Campaign([leg], {"new": {}}).completion()
        taken[kind] = done.campaign["new"], mission.reliability()
    assert list(taken) == ["votes"]
    for found, own in taken.values():
        assert found == pytest.approx(own, rel=1e-13)


@pytest.mark.parametrize("given", ["model", "covariates"])
def test_a_life_every_phase_sets_alike_is_the_component_s(given):
    # A pump run at load 2 in both phases (125 on average, not its node's
    # 500 at load 1), or on a model of the phases' own as short.
    node = RegressionNode(catalogue.ph(), covariates=[1.0])
    line = NonRepairableRBD([("s", "pump"), ("pump", "t")], {"pump": node})
    hard = RegressionNode(catalogue.ph(), covariates=[2.0])
    rate = -np.log(float(np.ravel(hard.sf(100.0))[0])) / 100.0
    assert rate == pytest.approx(1 / 125.0, rel=1e-6)
    setting = (
        BlockSetting(covariates=[2.0])
        if given == "covariates"
        else BlockSetting(model=surv.Exponential.from_params([rate]))
    )
    mission = PhasedMission.from_diagram(
        line,
        [
            MissionPhase("up", 4.0, blocks={"pump": setting}),
            MissionPhase("on", 6.0, blocks={"pump": setting}),
        ],
    )
    # Three missions of 10 h each.
    campaign = Campaign([Leg("fly", mission, count=3)], {"A": {"pump": 70.0}})
    works = np.exp(-30.0 * rate)
    assert campaign.completion().campaign["A"] == pytest.approx(works, 1e-12)
    found = campaign.failures()
    assert found.demands["pump"][0] == pytest.approx(1.0 - works, 1e-12)
    # The simulation draws the same life.
    if given == "model":
        drawn = campaign.completion(
            method="simulate", mc_samples=20_000, seed=5
        )
        error = np.sqrt(works * (1.0 - works) / 20_000)
        assert abs(drawn.campaign["A"] - works) < 4.0 * error


def test_missions_whose_lives_change_by_phase_are_one_mission():
    # What a leg's refusal says to do: every mission's phases, one after
    # another, are one mission, its chance that they all succeed.
    line = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": GENERATOR})
    hard = BlockSetting(model=surv.Exponential.from_params([0.05]))

    def flights(count):
        return PhasedMission.from_diagram(
            line,
            [
                phase
                for k in range(count)
                for phase in (
                    MissionPhase((k, "up"), 2.0, blocks={"a": hard}),
                    MissionPhase((k, "on"), 8.0),
                )
            ],
        )

    with pytest.raises(ValueError, match="make one mission of them all"):
        Leg("fly", flights(1), count=5)
    assert flights(5).reliability() == pytest.approx(
        np.exp(-5 * (2.0 * 0.05 + 8.0 / 600.0)), rel=1e-12
    )


@pytest.mark.parametrize("family", ["ph", "weibull_aft"])
def test_legs_at_other_covariates_are_campaigns_handed_on(family):
    # As the refusal says: the state after the first leg starts a campaign
    # of the second, the pump's age times the factor given where the load
    # rescales its time. Together they are the mission of both.
    fit = getattr(catalogue, family)()

    def line(load):
        return NonRepairableRBD(
            [("s", "pump"), ("pump", "t")],
            {"pump": RegressionNode(fit, covariates=[load])},
        )

    easy = Leg("easy", line(1.0), duration=60.0)
    hard = Leg("hard", line(2.0), duration=10.0)
    with pytest.raises(ValueError, match="make the legs separate") as refused:
        Campaign([easy, hard], {"A": {}})
    given = re.search(r"ages of 'pump' times ([\d.e+-]+),", str(refused.value))
    assert (given is None) == (family == "ph")
    factor = 1.0 if given is None else float(given[1])

    first = Campaign([easy], {"A": {}})
    state = first.hand_off("easy", failed={})
    age = state.members["A"]["pump"].age
    assert age == 60.0
    second = Campaign([hard], {"A": {"pump": age * factor}})
    both = PhasedMission.from_diagram(
        line(1.0),
        [
            MissionPhase("easy", 60.0),
            MissionPhase(
                "hard", 10.0, blocks={"pump": BlockSetting(covariates=[2.0])}
            ),
        ],
    )
    assert first.completion().campaign["A"] * second.completion().campaign[
        "A"
    ] == pytest.approx(both.reliability(), rel=1e-5)


def test_a_component_failed_at_the_start_fails_what_needs_it():
    campaign = Campaign(
        legs(), {"A": {**AGES["A"], "g1": NodeState(age=90.0, alive=False)}}
    )
    hand = (
        left(ENGINE, 300.0, ENDS) ** 2
        * left(GENERATOR, 400.0, ENDS)
        * left(NAV, 500.0, NAV_ENDS)
    )
    np.testing.assert_allclose(campaign.completion().through["A"], hand, 1e-12)
    down = Campaign(legs(), {"A": {"e1": NodeState(age=5.0, alive=False)}})
    np.testing.assert_array_equal(down.completion().through["A"], np.zeros(3))


def test_stock_no_leg_draws_on_changes_nothing():
    ferry, sortie = missions()
    untouched = Campaign(
        [Leg("out", PhasedMission(ferry), count=3, spares=False)],
        {"A": AGES["A"]},
        stock={"e1": 2, "nav": 1},
    )
    bare = Campaign(
        [Leg("out", PhasedMission(ferry), count=3, spares=False)],
        {"A": AGES["A"]},
    )
    np.testing.assert_array_equal(
        untouched.completion().through["A"], bare.completion().through["A"]
    )
    at = untouched.states()
    np.testing.assert_array_equal(at.stock["e1"], [2.0])
    np.testing.assert_array_equal(at.stock_distribution["e1"], [[0, 0, 1.0]])
    np.testing.assert_array_equal(untouched.failures().issued["e1"], [0.0])


# -- failures and states, a place at a time -------------------------


def test_with_nothing_swapped_the_failures_and_states_are_closed_forms():
    campaign = fleet()
    found, at = campaign.failures(), campaign.states()
    assert found.method == at.method == "exact"
    np.testing.assert_array_equal(at.operated, ENDS)
    np.testing.assert_array_equal(at.elapsed, [18.0, 1458.0, 1476.0])
    demands = {part: np.zeros(3) for part in campaign.stock}
    for member in "ABC":
        for node, model in MODELS.items():
            age = AGES[member].get(node, 0.0)
            failed = 1.0 - left(model, age, ENDS)
            np.testing.assert_allclose(
                at.failed[member][node], failed, rtol=1e-11
            )
            in_leg = np.diff(np.concatenate([[0.0], failed]))
            np.testing.assert_allclose(
                found.failures[member][node], in_leg, rtol=1e-9
            )
            np.testing.assert_allclose(at.age[member][node], age + ENDS, 1e-12)
            demands[campaign.parts[node]] += in_leg
    for part, expected in demands.items():
        np.testing.assert_allclose(found.demands[part], expected, rtol=1e-9)
        np.testing.assert_array_equal(found.issued[part], np.zeros(3))
        np.testing.assert_array_equal(at.stock[part], np.zeros(3))
    # The use case's numbers.
    np.testing.assert_allclose(
        [found.demands[part] for part in ("engine", "generator", "nav")],
        [
            [0.0250, 0.3160, 0.0357],
            [0.1773, 1.5091, 0.1275],
            [0.0215, 0.2069, 0.0199],
        ],
        atol=5e-5,
    )
    np.testing.assert_allclose(
        found.failures["B"]["e1"], [0.01044, 0.10233, 0.00999], atol=5e-6
    )
    np.testing.assert_allclose(
        at.failed["B"]["e1"], [0.01044, 0.11277, 0.12276], atol=5e-6
    )
    np.testing.assert_array_equal(at.age["B"]["e1"], [1218.0, 1398.0, 1416.0])
    assert "'deployed' 2.03207" in repr(found)
    assert "CampaignStates(exact" in repr(at)


def followed(life, legs, stock):
    """A new unit flown through ``legs`` (each its missions' count, their
    hours, whether it swaps and whether it repairs) with ``stock`` spares, by
    the chance of each state it can be in: its age, whether it works, and the
    spares left. By leg, the expected missions completed, failures and units
    issued, and the chance it is failed at the end; and at the campaign's end
    the mean age of a unit that works."""
    alive = float(np.ravel(life.sf(0.0))[0])
    states = {(0.0, True, stock): alive, (0.0, False, stock): 1.0 - alive}
    completed, failures, issued, failed = np.zeros((4, len(legs)))
    failures[0] = 1.0 - alive

    def after(leg, outcomes):
        reached = {}
        for state, chance in states.items():
            for share, to in outcomes(leg, *state, chance):
                reached[to] = reached.get(to, 0.0) + chance * share
        return reached

    def fly(leg, age, works, spares, chance):
        hours = legs[leg][1]
        lasts = float(left(life, age, hours)[0]) if works else 0.0
        completed[leg] += chance * lasts
        failures[leg] += chance * (works - lasts)
        yield lasts, (age + hours, True, spares)
        yield 1.0 - lasts, (0.0, False, spares)

    def swap(leg, age, works, spares, chance):
        if works or not spares:
            yield 1.0, (age, works, spares)
            return
        issued[leg] += chance
        yield from repair(leg, age, works, spares - 1, chance)

    def repair(leg, age, works, spares, chance):
        if works:
            yield 1.0, (age, works, spares)
            return
        failures[leg] += chance * (1.0 - alive)
        yield alive, (0.0, True, spares)
        yield 1.0 - alive, (0.0, False, spares)

    for leg, (count, _, swaps, repairs) in enumerate(legs):
        done = [swap] * swaps + [repair] * repairs
        for step in [swap] * swaps + [fly, *done] * count:
            states = after(leg, step)
        failed[leg] = sum(p for (_, up, _), p in states.items() if not up)
    works = {age: 0.0 for age, up, _ in states if up}
    for (age, up, _), chance in states.items():
        if up:
            works[age] += chance
    mean = sum(a * p for a, p in works.items()) / sum(works.values())
    return completed, failures, issued, failed, mean


@pytest.mark.parametrize(
    "swaps, repairs, stock",
    [(False, False, 0), (True, False, 2), (True, True, 1), (False, True, 0)],
)
def test_a_new_unit_may_be_dead_on_arrival(swaps, repairs, stock):
    # 1 in 10 is. One found so gives way at the next swap or repair, to one
    # that may be too.
    life = surv.Weibull.from_params([400.0, 2.0], f0=0.1)
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    campaign = Campaign(
        [
            Leg(
                name,
                PhasedMission([("run", hours, one)]),
                count=count,
                spares=swaps,
                **({"every": 200.0, "repair_time": 5.0} if repairs else {}),
            )
            for name, count, hours in (("out", 3, 100.0), ("back", 2, 50.0))
        ],
        members={"m": {}},
        stock={"a": stock},
    )
    legs = [(3, 100.0, swaps, repairs), (2, 50.0, swaps, repairs)]
    completed, failures, issued, failed, age = followed(life, legs, stock)
    found, at = campaign.failures(), campaign.states()
    np.testing.assert_allclose(
        campaign.missions_completed().completed["m"], completed, rtol=1e-12
    )
    np.testing.assert_allclose(found.failures["m"]["a"], failures, rtol=1e-12)
    np.testing.assert_allclose(found.issued["a"], issued, rtol=1e-12)
    np.testing.assert_allclose(at.failed["m"]["a"], failed, rtol=1e-12)
    assert at.age["m"]["a"][-1] == pytest.approx(age, rel=1e-12)
    if not swaps and not repairs:
        np.testing.assert_allclose(
            campaign.completion().through["m"],
            np.ravel(life.sf(np.array([300.0, 400.0]))),
            rtol=1e-12,
        )


def test_a_unit_that_has_run_has_not_been_dead_on_arrival():
    life = surv.Weibull.from_params([400.0, 2.0], f0=0.1)
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    campaign = Campaign(
        [Leg("out", PhasedMission([("run", 100.0, one)]), count=2)],
        members={"m": {"a": 50.0}},
    )
    lasts = np.exp((50.0 / 400.0) ** 2 - (250.0 / 400.0) ** 2)
    done, at = campaign.completion(), campaign.states()
    assert done.through["m"][0] == pytest.approx(lasts, rel=1e-12)
    assert at.failed["m"]["a"][0] == pytest.approx(1.0 - lasts, rel=1e-12)


def test_a_failed_component_with_no_stock_stays_failed():
    campaign = Campaign(
        legs(), {"A": {"nav": NodeState(age=40.0, alive=False)}}
    )
    found, at = campaign.failures(), campaign.states()
    np.testing.assert_array_equal(found.failures["A"]["nav"], np.zeros(3))
    np.testing.assert_array_equal(at.failed["A"]["nav"], np.ones(3))
    assert np.isnan(at.age["A"]["nav"]).all()


def test_a_spare_nav_unit_of_its_own_is_the_use_cases_sum():
    # UC-77: aircraft A alone with one spare nav unit, by hand.
    rate = 1 / 2500.0
    p = -np.expm1(-18 * rate)
    q = -np.expm1(-180 * rate)
    k = np.arange(1, 61)
    first = np.exp(-3 * rate * (k - 1)) * -np.expm1(-3 * rate)
    r = np.sum(first * -np.expm1(-3 * rate * (60 - k)))
    assert r == pytest.approx(0.0024307, abs=5e-8)
    campaign = fleet({"nav": 1}, members=["A"])
    found, at = campaign.failures(), campaign.states()
    deployed = p * q + (1 - p) * (q + r)
    down = p * q + (1 - p) * r
    home = (1 - down) * p
    np.testing.assert_allclose(
        found.failures["A"]["nav"], [p, deployed, home], rtol=1e-11
    )
    np.testing.assert_allclose(
        found.demands["nav"], [p, deployed, home], 1e-11
    )
    used = p + (1 - p) * q
    np.testing.assert_allclose(found.issued["nav"], [0.0, used, 0.0], 1e-11)
    np.testing.assert_allclose(
        at.failed["A"]["nav"], [p, down, down + home], rtol=1e-11
    )
    np.testing.assert_allclose(at.stock["nav"], [1.0, 1 - used, 1 - used])
    np.testing.assert_allclose(
        at.stock_distribution["nav"],
        [[0.0, 1.0], [used, 1 - used], [used, 1 - used]],
        atol=1e-15,
    )
    assert deployed == pytest.approx(0.071882, abs=5e-7)
    assert used == pytest.approx(0.076145, abs=5e-7)
    assert down == pytest.approx(0.0029116, abs=5e-8)
    assert home == pytest.approx(0.0071533, abs=5e-8)
    # The other components, never swapped, are as without the spare.
    bare = fleet(members=["A"]).failures()
    for node in ("e1", "e2", "g1", "g2"):
        np.testing.assert_array_equal(
            found.failures["A"][node], bare.failures["A"][node]
        )


def plain_line(runs, seed):
    """One wearing unit with two spares of its own through three legs
    (the second and third drawing on the stock), a campaign at a time,
    from the rules: swapped before a drawing leg's first mission and
    after each of its missions while a spare is left."""
    rng = np.random.default_rng(seed)
    life = surv.Weibull.from_params([60.0, 2.2])
    plan = [(4, 5.0, False), (20, 5.0, True), (6, 10.0, True)]
    failures = np.zeros((runs, 3))
    issued = np.zeros((runs, 3))
    failed = np.zeros((runs, 3))
    stock = np.zeros((runs, 3))
    ages = np.full((runs, 3), np.nan)
    for run in range(runs):
        # The unit is 30 old at the start.
        u = rng.random()
        fails = float(life.qf(1.0 - u * float(life.sf(30.0)))) - 30.0
        born, now, spares = -30.0, 0.0, 2
        for index, (count, hours, draws) in enumerate(plan):
            for mission in range(count + 1):
                if draws and fails <= now and spares:
                    spares -= 1
                    issued[run, index] += 1
                    born = now
                    fails = now + float(life.qf(rng.random()))
                if mission == count:
                    break
                if now < fails <= now + hours:
                    failures[run, index] += 1
                now += hours
            failed[run, index] = fails <= now
            stock[run, index] = spares
            if fails > now:
                ages[run, index] = now - born
    return failures, issued, failed, stock, ages


def test_a_wearing_unit_with_two_spares_against_a_plain_simulation():
    life = surv.Weibull.from_params([60.0, 2.2])
    unit = NonRepairableRBD([("s", "u"), ("u", "t")], {"u": life})
    run5 = PhasedMission([("run", 5.0, unit)])
    run10 = PhasedMission([("start", 1.0, unit), ("run", 9.0, unit)])
    campaign = Campaign(
        [
            Leg("out", run5, count=4, spares=False),
            Leg("work", run5, count=20),
            Leg("back", run10, count=6),
        ],
        {"x": {"u": 30.0}},
        stock={"u": 2},
    )
    found, at = campaign.failures(), campaign.states()
    # The runs and the seed were fixed before running.
    runs = 40_000
    failures, issued, failed, stock, ages = plain_line(runs, seed=77)

    def agrees(exact, samples, chance=False):
        # Within four standard errors: a mean's from the samples, a
        # chance's from the exact value (the samples' is 0 where an
        # event of chance 2e-7 is not seen in 40,000 runs).
        counted = np.sum(~np.isnan(samples), axis=0)
        mean = np.nanmean(samples, axis=0)
        if chance:
            error = np.sqrt(exact * (1.0 - exact) / counted)
        else:
            error = np.nanstd(samples, axis=0) / np.sqrt(counted)
        assert np.all(np.abs(mean - exact) <= 4.0 * error + 1e-12), (
            exact,
            mean,
            error,
        )

    agrees(found.failures["x"]["u"], failures)
    agrees(found.issued["u"], issued)
    agrees(at.failed["x"]["u"], failed, chance=True)
    agrees(at.stock["u"], stock)
    agrees(at.age["x"]["u"], ages)
    for count in range(3):
        agrees(
            at.stock_distribution["u"][:, count], stock == count, chance=True
        )
    # What must hold: the stock's chances sum to 1, the units issued are
    # the stock gone, and each failure leaves the place failed or is
    # swapped.
    np.testing.assert_allclose(at.stock_distribution["u"].sum(axis=1), 1.0)
    np.testing.assert_allclose(
        np.cumsum(found.issued["u"]), 2.0 - at.stock["u"], atol=1e-13
    )
    np.testing.assert_allclose(
        np.cumsum(found.failures["x"]["u"]),
        np.cumsum(found.issued["u"]) + at.failed["x"]["u"],
        atol=1e-13,
    )


def test_a_part_at_several_places_with_no_stock_is_still_exact():
    # Six generators and six engines, and only a nav unit in the kit:
    # but a nav unit is fitted in three aircraft.
    with pytest.raises(NotImplementedError, match="'nav' \\(3 places\\)"):
        fleet({"nav": 1}).failures()
    one = fleet({"nav": 1}, members=["B"])
    assert one.failures().demands["engine"].sum() > 0.0


def test_the_exact_values_refuse_what_feeds_back():
    kit = fleet({"engine": 1, "generator": 2})
    with pytest.raises(NotImplementedError, match="swap failed\\s+components"):
        kit.completion()
    for method, what in (
        (kit.failures, "expected failures"),
        (kit.states, "states"),
    ):
        with pytest.raises(NotImplementedError) as refused:
            method()
        message = str(refused.value)
        assert f"The {what} of a campaign" in message
        assert "'engine' (6 places), 'generator' (6 places)" in message
    report = kit.analysis_routes()
    assert report["completion"].route == "refused"
    assert report["failures"].reason == str(refused.value).replace(
        "The states", "The expected failures"
    )
    assert report["hand_off"].route == "exact"
    assert "completion: refused" in str(report)


def test_the_results_go_through_json():
    campaign = fleet({"nav": 1}, members=["A"])
    bare = fleet()
    for result in (bare.completion(), campaign.failures(), campaign.states()):
        read = json.loads(json.dumps(result.to_dict()).replace("NaN", "null"))
        assert read["legs"] == ["ferry out", "deployed", "ferry home"]
        assert read["method"] == "exact"
    assert json.loads(json.dumps(bare.completion().to_dict()))["through"][
        "C"
    ] == pytest.approx([0.990385, 0.799732, 0.776379], abs=5e-7)
    assert campaign.states().to_dict()["stock_distribution"]["nav"][0] == [
        0.0,
        1.0,
    ]


@pytest.mark.parametrize("c", [1e-6, 1e6])
def test_the_exact_values_do_not_depend_on_the_unit(c):
    one, other = fleet(), fleet(c=c)
    done, scaled = one.completion(), other.completion()
    for member in "ABC":
        np.testing.assert_allclose(
            scaled.through[member], done.through[member], rtol=1e-9
        )
    spare, scaled_spare = (
        fleet({"nav": 1}, members=["A"]),
        fleet({"nav": 1}, members=["A"], c=c),
    )
    found, there = spare.failures(), scaled_spare.failures()
    at, at_there = spare.states(), scaled_spare.states()
    for node in MODELS:
        np.testing.assert_allclose(
            there.failures["A"][node], found.failures["A"][node], rtol=1e-8
        )
        np.testing.assert_allclose(
            at_there.failed["A"][node], at.failed["A"][node], rtol=1e-8
        )
        np.testing.assert_allclose(
            at_there.age["A"][node], at.age["A"][node] * c, rtol=1e-9
        )
    np.testing.assert_allclose(at_there.operated, at.operated * c)
    np.testing.assert_allclose(at_there.elapsed, at.elapsed * c)
    np.testing.assert_allclose(at_there.stock["nav"], at.stock["nav"], 1e-9)
