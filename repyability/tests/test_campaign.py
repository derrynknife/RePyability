"""Campaigns (#628, UC-77 of the maintenance README): legs, the campaign
and the state handed from one leg to the next."""

import json

import pytest
import surpyval as surv

from repyability import (
    BetaFactor,
    BlockSetting,
    Campaign,
    CampaignState,
    CCFGroup,
    Leg,
    MissionPhase,
    NodeState,
    NonRepairableRBD,
    PhasedMission,
    RegressionNode,
)
from repyability.tests import catalogue

ENGINE = surv.Weibull.from_params([2000.0, 1.5])
GENERATOR = surv.Exponential.from_params([1 / 600.0])
NAV = surv.Exponential.from_params([1 / 2500.0])
MODELS = {
    "e1": ENGINE,
    "e2": ENGINE,
    "g1": GENERATOR,
    "g2": GENERATOR,
    "nav": NAV,
}
PARTS = {"e1": "engine", "e2": "engine", "g1": "generator", "g2": "generator"}
#: UC-77's fleet: each aircraft's components' ages.
AGES = {
    "A": {"e1": 300.0, "e2": 300.0, "g1": 100.0, "g2": 400.0, "nav": 500.0},
    "B": {"e1": 1200.0, "e2": 50.0, "nav": 2000.0},
    "C": {"g1": 800.0, "g2": 800.0},
}


def diagram(edges, models=None, scale=1.0):
    models = models or scaled(scale)
    used = {n for edge in edges for n in edge} - {"s", "t"}
    return NonRepairableRBD(edges, {n: models[n] for n in used})


def scaled(c):
    """UC-77's models with their times in a unit ``c`` times smaller."""
    if c == 1.0:
        return MODELS
    engine = surv.Weibull.from_params([2000.0 * c, 1.5])
    generator = surv.Exponential.from_params([1 / (600.0 * c)])
    nav = surv.Exponential.from_params([1 / (2500.0 * c)])
    return {
        "e1": engine,
        "e2": engine,
        "g1": generator,
        "g2": generator,
        "nav": nav,
    }


def both(scale=1.0):
    # Both engines and a generator.
    return diagram(
        [
            ("s", "e1"),
            ("e1", "e2"),
            ("e2", "g1"),
            ("e2", "g2"),
            ("g1", "t"),
            ("g2", "t"),
        ],
        scale=scale,
    )


def either(scale=1.0):
    # An engine, a generator and the nav unit.
    return diagram(
        [
            ("s", "e1"),
            ("s", "e2"),
            ("e1", "g1"),
            ("e1", "g2"),
            ("e2", "g1"),
            ("e2", "g2"),
            ("g1", "nav"),
            ("g2", "nav"),
            ("nav", "t"),
        ],
        scale=scale,
    )


def missions(c=1.0):
    """UC-77's ferry flight and sortie, as phases."""
    two, one = both(c), either(c)
    ferry = [
        ("take-off", 0.2 * c, two),
        ("cruise", 5.5 * c, one),
        ("landing", 0.3 * c, two),
    ]
    sortie = [
        ("take-off", 0.2 * c, two),
        ("task", 2.0 * c, one),
        ("recovery", 0.8 * c, two),
    ]
    return ferry, sortie


def legs(c=1.0):
    ferry, sortie = missions(c)
    return [
        Leg("ferry out", PhasedMission(ferry), count=3, spares=False),
        Leg("deployed", PhasedMission(sortie), count=60, every=24.0 * c),
        Leg("ferry home", PhasedMission(ferry), count=3, spares=False),
    ]


def fleet(stock=None, c=1.0, members=None):
    """UC-77's campaign, with a kit ``stock``."""
    ages = {
        member: {node: age * c for node, age in states.items()}
        for member, states in AGES.items()
        if members is None or member in members
    }
    return Campaign(legs(c), ages, stock=stock, parts=PARTS)


# -- a leg -------------------------------------------------------------


def test_a_leg_of_missions_and_a_period():
    ferry, sortie = missions()
    leg = Leg("deployed", PhasedMission(sortie), count=60, every=24.0)
    assert (leg.count, leg.mission_time) == (60, 3.0)
    assert leg.operating_time == 180.0
    assert leg.elapsed == 1440.0
    assert [name for name, _, _ in leg.phases] == [
        "take-off",
        "task",
        "recovery",
    ]
    assert list(leg.components) == ["e1", "e2", "g1", "g2", "nav"]
    assert leg.spares is True
    # A cadence only sets the time the leg takes.
    assert Leg("x", PhasedMission(sortie), count=60).elapsed == 180.0
    period = Leg("season", either(), duration=2000.0, duty=0.25)
    assert (period.count, period.mission_time) == (1, 500.0)
    assert (period.operating_time, period.elapsed) == (500.0, 2000.0)
    assert [(name, hours) for name, hours, _ in period.phases] == [
        ("season", 500.0)
    ]
    assert "60 missions of 3" in repr(leg)
    assert "duty 0.25" in repr(period)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"duration": 5.0}, "duration and duty are a period's"),
        ({"duty": 0.5}, "duration and duty are a period's"),
        ({"count": 0}, "count must be a whole number, at least 1"),
        ({"count": 2.5}, "count must be a whole number"),
        ({"count": True}, "count must be a whole number"),
        ({"every": 2.0}, "at least the mission's duration"),
        ({"every": "24"}, "every must be a finite number"),
        ({"every": float("inf")}, "every must be a finite number"),
    ],
)
def test_a_leg_of_missions_refuses(arguments, message):
    _, sortie = missions()
    with pytest.raises(ValueError, match=message):
        Leg("deployed", PhasedMission(sortie), **arguments)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"duration": 5.0, "count": 2}, "count and every are a mission's"),
        ({"duration": 5.0, "every": 2.0}, "count and every are a mission's"),
        ({}, "duration must be a positive, finite number"),
        ({"duration": 0.0}, "duration must be a positive"),
        ({"duration": "5"}, "duration must be a positive"),
        ({"duration": 5.0, "duty": 0.0}, "duty must be a number above 0"),
        ({"duration": 5.0, "duty": 1.5}, "duty must be a number above 0"),
        ({"duration": 5.0, "duty": True}, "duty must be a number above 0"),
    ],
)
def test_a_period_refuses(arguments, message):
    with pytest.raises(ValueError, match=message):
        Leg("season", either(), **arguments)


def test_a_leg_refuses_what_is_not_an_operation_or_a_flag():
    with pytest.raises(TypeError, match="must be a PhasedMission"):
        Leg("x", "a mission")
    with pytest.raises(TypeError, match="spares must be True or False"):
        Leg("x", either(), duration=1.0, spares=1)
    with pytest.raises(TypeError, match="name must be hashable"):
        Leg(["x"], either(), duration=1.0)


def test_a_leg_refuses_the_missions_it_does_not_play():
    pair = NonRepairableRBD(
        [("s", "g1"), ("s", "g2"), ("g1", "t"), ("g2", "t")],
        {"g1": GENERATOR, "g2": GENERATOR},
    )
    phases = [("run", 5.0, pair)]
    repaired = PhasedMission(phases, repairability={"g1": GENERATOR})
    with pytest.raises(ValueError, match="repaired during its phases"):
        Leg("x", repaired)
    grouped = PhasedMission(
        phases, ccf_groups=[CCFGroup(["g1", "g2"], BetaFactor(0.1, "rate"))]
    )
    with pytest.raises(ValueError, match="common-cause groups"):
        Leg("x", grouped)
    standby = PhasedMission.from_diagram(
        pair, [MissionPhase("run", 5.0, blocks={"g2": "standby"})]
    )
    with pytest.raises(ValueError, match="on standby or guaranteed"):
        Leg("x", standby)
    guaranteed = PhasedMission.from_diagram(
        pair,
        [
            MissionPhase(
                "run", 5.0, blocks={"g2": BlockSetting(state="guaranteed")}
            )
        ],
    )
    with pytest.raises(ValueError, match="on standby or guaranteed"):
        Leg("x", guaranteed)
    # A life that is the phase's own changes by phase.
    for setting in (
        BlockSetting(model=ENGINE),
        BlockSetting(covariates=[2.0]),
    ):
        node = RegressionNode(catalogue.ph(), covariates=[1.0])
        line = NonRepairableRBD([("s", "g1"), ("g1", "t")], {"g1": node})
        changing = PhasedMission.from_diagram(
            line,
            [
                MissionPhase("up", 5.0, blocks={"g1": setting}),
                MissionPhase("on", 5.0),
            ],
        )
        with pytest.raises(ValueError, match="component 'g1' changes by phas"):
            Leg("x", changing)
    # One drawn as a diagram whose phases only leave blocks out is taken.
    plain = PhasedMission.from_diagram(
        pair, [MissionPhase("run", 5.0, blocks={"g2": "not_needed"})]
    )
    assert Leg("x", plain).operating_time == 5.0
    with pytest.raises(ValueError, match="no duration"):
        Leg("x", PhasedMission([("check", 0.0, pair)]))
    shared = NonRepairableRBD(
        [("s", "g1"), ("s", "g2"), ("g1", "t"), ("g2", "t")],
        {"g1": GENERATOR, "g2": GENERATOR},
        ccf_groups=[CCFGroup(["g1", "g2"], BetaFactor(0.1))],
    )
    with pytest.raises(ValueError, match="common-cause groups"):
        Leg("x", shared, duration=5.0)


def test_a_leg_refuses_a_component_with_no_life():
    on_demand = NonRepairableRBD(
        [("s", "g1"), ("g1", "start"), ("start", "t")],
        {
            "g1": GENERATOR,
            "start": surv.FixedEventProbability.from_params(0.1),
        },
    )
    with pytest.raises(ValueError, match="component 'start' has no life"):
        Leg("x", on_demand, duration=5.0)


# -- a campaign --------------------------------------------------------


def test_a_campaign_names_every_component_part_and_member():
    campaign = fleet({"engine": 1, "generator": 2})
    assert list(campaign.components) == ["e1", "e2", "g1", "g2", "nav"]
    assert campaign.parts == {**PARTS, "nav": "nav"}
    assert campaign.stock == {"engine": 1, "generator": 2, "nav": 0}
    assert campaign.members["B"] == {
        "e1": NodeState(age=1200.0),
        "e2": NodeState(age=50.0),
        "g1": NodeState(),
        "g2": NodeState(),
        "nav": NodeState(age=2000.0),
    }
    state = campaign.state
    assert isinstance(state, CampaignState)
    assert (state.operated, state.elapsed) == (0.0, 0.0)
    assert state.members == campaign.members
    assert state.stock == campaign.stock
    assert "3 legs" in repr(campaign) and "3 members" in repr(campaign)


def test_a_campaign_refuses():
    ferry, sortie = missions()
    leg = Leg("a", PhasedMission(sortie))
    with pytest.raises(ValueError, match="at least one leg"):
        Campaign([], {"A": {}})
    with pytest.raises(TypeError, match="Each leg must be a Leg"):
        Campaign([PhasedMission(sortie)], {"A": {}})
    with pytest.raises(ValueError, match="Two legs are named 'a'"):
        Campaign([leg, leg], {"A": {}})
    with pytest.raises(ValueError, match="at least one member"):
        Campaign([leg], {})
    with pytest.raises(TypeError, match="members must be a mapping"):
        Campaign([leg], ["A"])
    with pytest.raises(TypeError, match="Member 'A': the states must be"):
        Campaign([leg], {"A": 300.0})
    with pytest.raises(ValueError, match="state for 'wing'"):
        Campaign([leg], {"A": {"wing": 1.0}})
    with pytest.raises(ValueError, match="must be an age"):
        Campaign([leg], {"A": {"e1": -1.0}})
    with pytest.raises(ValueError, match="must be an age"):
        Campaign([leg], {"A": {"e1": "300"}})
    with pytest.raises(ValueError, match="age and whether it is alive"):
        Campaign([leg], {"A": {"e1": NodeState(age=1.0, since_scheduled=2.0)}})
    with pytest.raises(ValueError, match="age and whether it is alive"):
        Campaign([leg], {"A": {"e1": NodeState(start_probability=0.9)}})
    with pytest.raises(ValueError, match="parts names 'wing'"):
        Campaign([leg], {"A": {}}, parts={"wing": "wing"})
    with pytest.raises(TypeError, match="parts must be a mapping"):
        Campaign([leg], {"A": {}}, parts=["engine"])
    with pytest.raises(ValueError, match="stock names 'engine'"):
        Campaign([leg], {"A": {}}, stock={"engine": 1})
    with pytest.raises(ValueError, match="stock of part 'engine'"):
        Campaign([leg], {"A": {}}, stock={"engine": 1.5}, parts=PARTS)
    with pytest.raises(ValueError, match="stock of part 'engine'"):
        Campaign([leg], {"A": {}}, stock={"engine": -1}, parts=PARTS)
    with pytest.raises(TypeError, match="stock must be a mapping"):
        Campaign([leg], {"A": {}}, stock=3)
    other = diagram(
        [("s", "e1"), ("e1", "t")],
        {"e1": surv.Weibull.from_params([900.0, 1.5])},
    )
    with pytest.raises(ValueError, match="different model in leg 'b'") as e:
        Campaign([leg, Leg("b", other, duration=5.0)], {"A": {}})
    # The refusal names the component and both ways out.
    message = str(e.value)
    assert "Give 'e1' the same model in every leg" in message
    assert "separate campaigns" in message and "hand_off" in message
    assert "members=state.members, stock=state.stock" in message
    assert "later step" in message


# -- the hand-off -------------------------------------------------------


def test_nothing_failed_ages_every_unit_the_legs_operating_time():
    campaign = fleet({"engine": 1, "generator": 2})
    state = campaign.state
    hours, days = 0.0, 0.0
    for leg, flown, taken in (
        ("ferry out", 18.0, 18.0),
        ("deployed", 180.0, 1440.0),
        ("ferry home", 18.0, 18.0),
    ):
        state = campaign.hand_off(leg, state=state)
        hours, days = hours + flown, days + taken
        assert (state.operated, state.elapsed) == (hours, days)
        assert state.stock == campaign.stock
        for member, units in state.members.items():
            for node, unit in units.items():
                start = campaign.members[member][node].age
                assert unit == NodeState(age=start + hours)


def test_a_failed_component_stays_failed_where_nothing_is_swapped():
    campaign = fleet({"engine": 1, "generator": 2})
    # The ferry out draws on no stock.
    after = campaign.hand_off("ferry out", failed={"B": {"e1": 7.5}})
    assert after.members["B"]["e1"] == NodeState(age=1207.5, alive=False)
    assert after.members["B"]["e2"] == NodeState(age=68.0)
    assert after.stock == campaign.stock
    # The deployed leg swaps it before its first sortie.
    deployed = campaign.hand_off("deployed", state=after)
    assert deployed.members["B"]["e1"] == NodeState(age=180.0)
    assert deployed.stock == {"engine": 0, "generator": 2, "nav": 0}
    # With no engine in the kit it stays failed, at the age it failed at.
    bare = fleet({"generator": 2})
    after = bare.hand_off("ferry out", failed={"B": {"e1": 7.5}})
    again = bare.hand_off("deployed", state=after)
    assert again.members["B"]["e1"] == NodeState(age=1207.5, alive=False)


def test_a_component_a_leg_does_not_use_still_ages_fails_and_is_swapped():
    # The first leg's diagram has only 'a'; 'b' is the campaign's too.
    unit = surv.Exponential.from_params([1 / 400.0])
    models = {"a": unit, "b": unit}
    alone = diagram([("s", "a"), ("a", "t")], models)
    both = diagram([("s", "a"), ("a", "b"), ("b", "t")], models)
    campaign = Campaign(
        [Leg("one", alone, duration=100.0), Leg("two", both, duration=50.0)],
        {"x": {"b": 30.0}},
        stock={"b": 1},
    )
    assert list(campaign.components) == ["a", "b"]
    # Nothing failed: 'b' is 100 hours older after the leg without it.
    assert campaign.hand_off("one").members["x"]["b"] == NodeState(age=130.0)
    # It can fail in that leg, and the leg's swap at its end replaces it.
    after = campaign.hand_off("one", failed={"x": {"b": 40.0}})
    assert after.members["x"]["b"] == NodeState(age=0.0)
    assert after.stock["b"] == 0
    # In a leg that draws on no stock it stays failed, at its age then.
    kept = Campaign(
        [Leg("one", alone, duration=100.0, spares=False)] + campaign.legs[1:],
        {"x": {"b": 30.0}},
        stock={"b": 1},
    )
    after = kept.hand_off("one", failed={"x": {"b": 40.0}})
    assert after.members["x"]["b"] == NodeState(age=70.0, alive=False)
    assert after.stock["b"] == 1


def test_a_swap_is_after_the_mission_and_the_new_unit_can_fail_too():
    campaign = fleet({"generator": 2}, members=["A"])
    start = campaign.hand_off("ferry out")
    # g1 fails in the second sortie (3 to 6 h) and is swapped at 6 h; the
    # unit fitted fails 100 h on and is swapped at 108 h; that one runs
    # to the leg's end, 72 h old.
    after = campaign.hand_off(
        "deployed", failed={"A": {"g1": [4.0, 106.0]}}, state=start
    )
    assert after.members["A"]["g1"] == NodeState(age=72.0)
    assert after.stock["generator"] == 0
    # A third failure finds the kit empty: the unit stays failed.
    third = campaign.hand_off(
        "deployed", failed={"A": {"g1": [4.0, 106.0, 170.0]}}, state=start
    )
    assert third.members["A"]["g1"] == NodeState(age=62.0, alive=False)
    # A failure in the last sortie is swapped at the leg's end.
    last = campaign.hand_off(
        "deployed", failed={"A": {"g2": 179.0}}, state=start
    )
    assert last.members["A"]["g2"] == NodeState(age=0.0)
    assert last.stock["generator"] == 1


def test_the_stock_is_served_in_the_campaigns_order():
    campaign = fleet({"generator": 2})
    start = campaign.hand_off("ferry out")
    # Three generators fail in the first sortie; the kit has two.
    failed = {"C": {"g1": 1.0}, "A": {"g2": 2.0}, "B": {"g2": 2.5, "g1": 0.5}}
    after = campaign.hand_off("deployed", failed=failed, state=start)
    assert after.stock["generator"] == 0
    assert after.members["A"]["g2"] == NodeState(age=177.0)
    assert after.members["B"]["g1"] == NodeState(age=177.0)
    assert after.members["B"]["g2"] == NodeState(age=20.5, alive=False)
    assert after.members["C"]["g1"] == NodeState(age=819.0, alive=False)


def test_a_period_swaps_at_its_start_and_its_end():
    pump = surv.Weibull.from_params([900.0, 1.8])
    line = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": pump, "b": pump},
    )
    campaign = Campaign(
        [
            Leg("high", line, duration=1000.0, duty=0.8),
            Leg("low", line, duration=2000.0, duty=0.25),
        ],
        {"line": {"a": NodeState(age=700.0, alive=False), "b": 40.0}},
        stock={"pump": 2},
        parts={"a": "pump", "b": "pump"},
    )
    high = campaign.hand_off("high", failed={"line": {"b": 300.0}})
    assert high.members["line"] == {
        "a": NodeState(age=800.0),
        "b": NodeState(age=0.0),
    }
    assert (high.stock, high.operated, high.elapsed) == (
        {"pump": 0},
        800.0,
        1000.0,
    )
    low = campaign.hand_off("low", failed={"line": {"a": 100.0}}, state=high)
    assert low.members["line"] == {
        "a": NodeState(age=900.0, alive=False),
        "b": NodeState(age=500.0),
    }
    assert (low.operated, low.elapsed) == (1300.0, 3000.0)


def test_the_legs_left_are_a_campaign_from_the_state():
    campaign = fleet({"engine": 1, "generator": 2})
    after = campaign.hand_off("ferry out", failed={"B": {"e1": 7.5}})
    rest = Campaign(
        campaign.legs[1:], after.members, stock=after.stock, parts=PARTS
    )
    assert rest.members == after.members
    assert rest.stock == after.stock
    then = rest.hand_off("deployed")
    assert then.members["B"]["e1"] == NodeState(age=180.0)
    assert then.stock["engine"] == 0


def test_the_hand_off_refuses():
    campaign = fleet({"generator": 1})
    start = campaign.hand_off("ferry out")
    with pytest.raises(ValueError, match="'patrol' is not a leg"):
        campaign.hand_off("patrol")
    with pytest.raises(ValueError, match="give the\\s+state at its start"):
        campaign.hand_off("deployed")
    with pytest.raises(TypeError, match="state must be a CampaignState"):
        campaign.hand_off("deployed", state=campaign.members)
    other = fleet({"generator": 1}, members=["A"])
    with pytest.raises(ValueError, match="state is not this campaign's"):
        campaign.hand_off("deployed", state=other.state)
    with pytest.raises(TypeError, match="failed must be a mapping"):
        campaign.hand_off("ferry out", failed=["e1"])
    with pytest.raises(TypeError, match="give a mapping of\\s+component"):
        campaign.hand_off("ferry out", failed={"A": 3.0})
    with pytest.raises(ValueError, match="failed names 'D'"):
        campaign.hand_off("ferry out", failed={"D": {"e1": 1.0}})
    with pytest.raises(ValueError, match="names 'wing'"):
        campaign.hand_off("ferry out", failed={"A": {"wing": 1.0}})
    for times in (0.0, 18.5, -1.0, "3", [], [5.0, 4.0], [5.0, 5.0], True):
        with pytest.raises(ValueError, match="operating time into the leg"):
            campaign.hand_off("ferry out", failed={"A": {"e1": times}})
    # Twice in a leg that swaps nothing, or in one mission.
    with pytest.raises(ValueError, match="could not have\\s+happened"):
        campaign.hand_off("ferry out", failed={"A": {"g1": [2.0, 9.0]}})
    with pytest.raises(ValueError, match="at 5 into the leg"):
        campaign.hand_off(
            "deployed", failed={"A": {"g1": [4.0, 5.0]}}, state=start
        )
    # A second swap, with one generator in the kit.
    with pytest.raises(ValueError, match="no part in stock"):
        campaign.hand_off(
            "deployed", failed={"A": {"g1": [4.0, 50.0, 90.0]}}, state=start
        )
    # A component failed at the start, with no engine in the kit.
    down = Campaign(
        legs(),
        {"A": {"e1": NodeState(age=10.0, alive=False)}},
        stock={"generator": 1},
        parts=PARTS,
    )
    with pytest.raises(ValueError, match="it was failed then"):
        down.hand_off("ferry out", failed={"A": {"e1": 3.0}})


def test_a_state_goes_through_json():
    campaign = fleet({"engine": 1, "generator": 2})
    after = campaign.hand_off("ferry out", failed={"B": {"e1": 7.5}})
    read = json.loads(json.dumps(after.to_dict()))
    assert read["stock"] == {"engine": 1, "generator": 2, "nav": 0}
    assert read["members"]["B"]["e1"]["age"] == 1207.5
    assert read["members"]["B"]["e1"]["alive"] is False
    assert (read["operated"], read["elapsed"]) == (18.0, 18.0)


@pytest.mark.parametrize("c", [1e-6, 1e6])
def test_the_hand_off_scales_with_the_unit(c):
    one, other = fleet({"generator": 2}), fleet({"generator": 2}, c=c)
    state, scaled_state = one.state, other.state
    for leg, failed in (
        ("ferry out", {"B": {"e1": 7.5}}),
        ("deployed", {"A": {"g1": [4.0, 106.0]}, "C": {"nav": 99.0}}),
        ("ferry home", None),
    ):
        state = one.hand_off(leg, failed=failed, state=state)
        times = failed and {
            member: {
                node: [t * c for t in ts] if isinstance(ts, list) else ts * c
                for node, ts in by_node.items()
            }
            for member, by_node in failed.items()
        }
        scaled_state = other.hand_off(leg, failed=times, state=scaled_state)
        assert scaled_state.stock == state.stock
        assert scaled_state.operated == pytest.approx(state.operated * c)
        assert scaled_state.elapsed == pytest.approx(state.elapsed * c)
        for member, units in state.members.items():
            for node, unit in units.items():
                there = scaled_state.members[member][node]
                assert there.alive == unit.alive
                assert there.age == pytest.approx(unit.age * c, rel=1e-12)
