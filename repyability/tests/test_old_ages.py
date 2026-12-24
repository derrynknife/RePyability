"""What is left of a unit that has come to an age that next to none of its
kind does, so that a float cannot tell the chance of it: a block that a phase
of its mission guarantees until then, a campaign's unit, and one of a diagram
from its state. Each against its cumulative hazard from then on, by hand."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BlockSetting,
    Campaign,
    Leg,
    MissionPhase,
    MissionProgramme,
    NodeState,
    NonRepairable,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RegressionNode,
    RepairableRBD,
    RepeatedNode,
    StandbyModel,
)
from repyability.maintenance import InspectionRounds, failure_finding_window
from repyability.maintenance._serviced_counts import ServicesAt
from repyability.maintenance._window_outcomes import window_costs
from repyability.schedule import UsageForecast, failures_by_period

WEARS = surv.Weibull.from_params([1.0, 12.0])
CONSTANT = surv.Exponential.from_params([1.0])


def spent(shape, age, used, scale=1.0):
    """The hazard that a Weibull life spends from ``age`` over ``used``, by
    the difference of the powers written so that it keeps its digits."""
    more = math.expm1(shape * math.log1p(used / age))
    return (age / scale) ** shape * more


#: A life, an age, a time from then on and the hazard spent in it. The
#: hazard by the ages is 57 to 24,000; a float's survival ends at 745.
AGED = [
    (WEARS, 1.4, 1e-4, spent(12.0, 1.4, 1e-4)),
    (WEARS, 1.7345, 1e-4, spent(12.0, 1.7345, 1e-4)),
    (WEARS, 1.8, 1e-4, spent(12.0, 1.8, 1e-4)),
    (WEARS, 2.2, 1e-5, spent(12.0, 2.2, 1e-5)),
    (CONSTANT, 744.5, 0.1, 0.1),
    (CONSTANT, 800.0, 0.1, 0.1),
]


def one(life):
    return NonRepairableRBD([("s", "x"), ("x", "t")], {"x": life})


def held(diagram, age, used, **how):
    """A mission that guarantees the diagram's blocks for ``age``, then uses
    them for ``used``."""
    blocks = [node for node in diagram.reliabilities if node not in "stv"]
    sure = dict.fromkeys(blocks, "guaranteed")
    return PhasedMission.from_diagram(
        diagram,
        [
            MissionPhase("held", age, blocks=sure),
            MissionPhase("used", used, **how),
        ],
    )


@pytest.mark.parametrize("life, age, used, hazard", AGED)
def test_a_block_guaranteed_until_it_is_old(life, age, used, hazard):
    mission = held(one(life), age, used)
    works, fails = math.exp(-hazard), -math.expm1(-hazard)
    # (To what the mission's clock, the age and the use added, rounds off.)
    rtol = 1e-15 * age / used * 50
    assert mission.reliability() == pytest.approx(works, rel=rtol)
    assert mission.unreliability() == pytest.approx(fails, rel=rtol)
    phases = mission.phase_failure_probabilities()
    assert phases["held"] == 0.0
    assert phases["used"] == pytest.approx(fails, rel=rtol)

    # Part of the way, the hazard is as good as constant.
    half = age + used / 2
    assert mission.reliability_over_time(half) == pytest.approx(
        math.exp(-hazard / 2), rel=1e-3
    )
    assert used * mission.df(half) == pytest.approx(
        hazard * math.exp(-hazard / 2), rel=1e-3
    )
    simulated = mission.reliability(method="simulate", mc_samples=4000, seed=1)
    assert abs(simulated - works) < 5 * math.sqrt(works * fails / 4000)


def test_a_vote_of_old_blocks():
    """Two of three, each past any age that its reliability is told at."""
    votes = NonRepairableRBD(
        [("s", b) for b in "abc"] + [(b, "v") for b in "abc"] + [("v", "t")],
        {**dict.fromkeys("abc", WEARS), "v": PerfectReliability},
        k={"v": 2},
    )
    mission = held(votes, 1.8, 1e-4)
    p = math.exp(-spent(12.0, 1.8, 1e-4))
    assert mission.reliability() == pytest.approx(
        p**2 * (3 - 2 * p), rel=1e-10
    )
    birnbaum = mission.birnbaum_importance()
    assert birnbaum["a"] == pytest.approx(2 * p * (1 - p), rel=1e-10)


def test_old_blocks_with_one_on_standby():
    """A spare as old as the block it takes over from, of a constant rate."""
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        dict.fromkeys("ab", CONSTANT),
    )
    mission = held(pair, 800.0, 0.1, blocks={"b": "standby"})
    assert mission.unreliability() == pytest.approx(
        1 - 1.1 * math.exp(-0.1), rel=1e-9
    )


def test_an_old_block_goes_on_with_another_life():
    """Guaranteed till it is old, a block that then lives by another model
    fails at that one's rate."""
    other = BlockSetting(model=surv.Exponential.from_params([0.5]))
    mission = held(one(WEARS), 1.8, 1.0, blocks={"x": other})
    assert mission.unreliability() == pytest.approx(
        1 - math.exp(-0.5), rel=1e-12
    )
    assert mission.df(1.8 + 0.5) == pytest.approx(
        0.5 * math.exp(-0.25), rel=1e-9
    )
    # The other way about: used till then, it is old on the new one.
    worn = BlockSetting(model=WEARS)
    mission = PhasedMission.from_diagram(
        one(surv.Exponential.from_params([1e-3])),
        [
            MissionPhase("out", 1.8),
            MissionPhase("back", 1e-4, blocks={"x": worn}),
        ],
    )
    lost = -math.expm1(-spent(12.0, 1.8, 1e-4))
    phases = mission.phase_failure_probabilities()
    assert phases["out"] == pytest.approx(-math.expm1(-1.8e-3), rel=1e-12)
    assert phases["back"] == pytest.approx(math.exp(-1.8e-3) * lost, rel=1e-10)


def test_a_block_put_on_a_life_that_has_ended_fails_as_the_phase_begins():
    ends = BlockSetting(model=surv.Uniform.from_params([0.0, 10.0]))
    mission = PhasedMission.from_diagram(
        one(surv.Exponential.from_params([0.01])),
        [
            MissionPhase("out", 12.0),
            MissionPhase("back", 1.0, blocks={"x": ends}),
        ],
    )
    assert mission.reliability() == 0.0
    out = -math.expm1(-0.12)
    exact = mission.phase_failure_probabilities()
    assert exact["out"] == pytest.approx(out, rel=1e-12)
    assert exact["back"] == pytest.approx(1 - out, rel=1e-12)
    drawn = mission.phase_failure_probabilities(
        method="simulate", mc_samples=2000, seed=1
    )
    assert drawn["out"] + drawn["back"] == 1.0
    assert abs(drawn["out"] - out) < 5 * math.sqrt(out * (1 - out) / 2000)


def test_a_block_whose_life_ended_while_guaranteed_fails_once_it_is_not():
    """It ages while it is guaranteed: past the end of its life it is spared
    until the phase is over, whatever model it goes on with."""
    other = BlockSetting(model=surv.Exponential.from_params([0.5]))
    mission = held(
        one(surv.Uniform.from_params([0.0, 10.0])),
        12.0,
        1.0,
        blocks={"x": other},
    )
    for how in ({}, {"method": "simulate", "mc_samples": 100, "seed": 1}):
        phases = mission.phase_failure_probabilities(**how)
        assert phases["held"] == 0.0 and phases["used"] == 1.0


@pytest.fixture(scope="module")
def fitted():
    """A fitted proportional-hazards Weibull, and its hazard at 0.4."""
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 1))
    x = 1000 * (rng.exponential(size=60) * np.exp(-Z[:, 0])) ** (1 / 3)
    model = surv.WeibullPH.fit(x=x, Z=Z)
    scale, shape, coefficient = model.params
    return RegressionNode(model, covariates=[0.4]), (
        lambda age, used: math.exp(0.4 * coefficient)
        * spent(shape, age, used, scale)
    )


def test_an_old_regression_block(fitted):
    """A regression block of a hazard of some 900 by now: what is left of it
    from its state, and once a phase no longer guarantees it."""
    block, hazard = fitted
    fails = -math.expm1(-hazard(9000.0, 0.2))
    assert 0.03 < fails < 0.1
    now = one(block).sf_given_state(0.2, {"x": NodeState(age=9000.0)})
    assert float(np.ravel(now)[0]) == pytest.approx(1 - fails, rel=1e-10)
    mission = held(one(block), 9000.0, 0.2)
    assert mission.unreliability() == pytest.approx(fails, rel=1e-9)


@pytest.mark.parametrize("life, age, used, hazard", AGED)
def test_a_campaign_of_old_units(life, age, used, hazard):
    """Two missions of an old unit: both succeed if it gets through both,
    and the first if it gets through that."""
    leg = Leg("l", PhasedMission([("fly", used / 2, one(life))]), count=2)
    campaign = Campaign([leg], {"m": {"x": age}})
    fails = -math.expm1(-hazard)
    size, five = 4000, 5 * math.sqrt(fails * (1 - fails) / 4000)
    for how, near in (
        ({}, pytest.approx(fails, rel=1e-9)),
        (
            {"method": "simulate", "mc_samples": size, "seed": 1},
            pytest.approx(fails, abs=five, rel=0),
        ),
    ):
        assert 1 - campaign.completion(**how).campaign["m"] == near
        assert campaign.failures(**how).failures["m"]["x"][0] == near
        assert campaign.states(**how).failed["m"]["x"][0] == near
    # (The hazard is as good as constant from one mission to the next.)
    assert campaign.missions_completed().completed["m"][0] == pytest.approx(
        math.exp(-hazard / 2) + math.exp(-hazard), rel=1e-3
    )


def test_a_campaign_s_unit_past_the_end_of_its_life_fails_at_once():
    ends = one(surv.Uniform.from_params([0.0, 10.0]))
    leg = Leg("l", PhasedMission([("fly", 1.0, ends)]))
    campaign = Campaign([leg], {"old": {"x": 12.0}, "new": {}})
    for how in ({}, {"method": "simulate", "mc_samples": 4000, "seed": 1}):
        done = campaign.completion(**how).campaign
        assert done["old"] == 0.0
        assert done["new"] == pytest.approx(0.9, abs=5 * 0.3 / 4000**0.5)


@pytest.mark.parametrize("age", [20.0, 70.0, 76.0, 2000.0])
def test_a_campaign_of_a_mixture_s_old_units_simulated(age):
    """A mixture has no inverse survival function: its units' lives were
    drawn through one less a small survival, which rounds to 1 from about 75
    of the slower mode's half an hour."""
    life = surv.MixtureModel.from_params(
        surv.Weibull, [[1.0, 1.0], [2.0, 1.0]], [0.3, 0.7]
    )
    leg = Leg("l", PhasedMission([("fly", 0.1, one(life))]))
    campaign = Campaign([leg], {"m": {"x": age}})
    # The units of the faster mode are gone by then.
    fails = -math.expm1(-0.05)
    found = campaign.completion(method="simulate", mc_samples=8000, seed=1)
    five = 5 * math.sqrt(fails * (1 - fails) / 8000)
    assert abs(1 - found.campaign["m"] - fails) < five


@pytest.mark.parametrize("age", [1.2, 1.5, 1.7])
def test_an_old_subassembly_simulated(age):
    """How few of a nested diagram's units are left is lost in one less it:
    from a hazard of some 36 (here 9, 130 and 580) such a unit never failed
    in a campaign's simulation, nor in a repaired diagram's."""
    used, size = 0.5 / (12 * age**11), 1000
    fails = -math.expm1(-spent(12.0, age, used))
    five = 5 * math.sqrt(fails * (1 - fails) / size)
    drawn = {"mc_samples": size, "seed": 1}

    leg = Leg("l", PhasedMission([("fly", used, one(one(WEARS)))]))
    campaign = Campaign([leg], {"m": {"x": age}})
    done = campaign.completion(method="simulate", **drawn).campaign["m"]
    assert abs(1 - done - fails) < five

    run = repaired(reliability=one(WEARS)).availability(
        used, state={"x": NodeState(age=age)}, control_variate=False, **drawn
    )
    assert abs(run.system_failures / size - fails) < five


COMPOSITES = [
    (StandbyModel([CONSTANT, CONSTANT]), 800.0),
    (RepeatedNode(WEARS, 2, "parallel"), 1.8),
    (one(WEARS), 1.8),
    (one(WEARS), 1.7345),  # (its reliability a float of one digit)
]


@pytest.mark.parametrize("life, age", COMPOSITES)
def test_what_is_left_of_a_life_known_by_its_reliability_is_refused(life, age):
    """A life worked out from others' is known by its reliability, which is 0
    by such an age whatever is left there: refused by name."""
    said = f"work at the age {age:g}, which next to no unit of its life"
    with pytest.raises(ValueError, match="Block 'x' is taken to " + said):
        held(one(life), age, 0.1)
    fly = PhasedMission([("fly", 0.1, one(life))])
    said = "Component 'x' of member 'm' is taken to " + said
    with pytest.raises(ValueError, match=said):
        Campaign([Leg("l", fly)], {"m": {"x": age}})
    with pytest.raises(ValueError, match=said):
        MissionProgramme(fly, {"m": {"x": age}}, [0.0])

    # Not where nothing is asked of it past there, or it has surely failed.
    never_used = PhasedMission.from_diagram(
        one(life), [MissionPhase("held", age, blocks={"x": "guaranteed"})]
    )
    assert never_used.reliability() == 1.0
    for how in ("working", "guaranteed"):
        long_gone = PhasedMission.from_diagram(
            one(life),
            [
                MissionPhase("long", 2 * age),
                MissionPhase("then", age, blocks={"x": how}),
                MissionPhase("on", 0.1),
            ],
        )
        assert long_gone.unreliability() == 1.0
    failed = {"m": {"x": NodeState(age=age, alive=False)}}
    assert Campaign([Leg("l", fly)], failed).completion().campaign["m"] == 0.0


def priced(life=CONSTANT):
    return NonRepairable(life, planned_cost=1.0, unplanned_cost=5.0)


def repaired(**task):
    unit = {
        "reliability": CONSTANT,
        "repairability": surv.Exponential.from_params([10.0]),
        **task,
    }
    return RepairableRBD([("s", "x"), ("x", "t")], {"x": unit})


def under_test(age):
    state = {"x": NodeState(age=age, since_scheduled=0.0)}
    unit = repaired(inspection={"interval": 0.3})
    return unit.point_unavailability([0.1, 0.4], state=state)


def first_failure(age):
    state = {"x": NodeState(age=age)}
    return repaired().first_failure_sf([0.1, 0.4], state=state)


#: What takes the values of a unit from its age over its chance of getting
#: there, and what each says where that cannot be told.
PART, UNIT = "chance of a part working", "chance of a unit working"
ASKED = {
    "failures": (
        UNIT,
        lambda age: priced().failures(0.4, age=age).probability,
    ),
    "costs over a window": (
        PART,
        lambda age: priced().cost_distribution(0.4, age=age).mean,
    ),
    "simulated costs": (
        PART,
        lambda age: priced()
        .cost_distribution(
            0.4, age=age, method="simulate", mc_samples=50, seed=1
        )
        .mean,
    ),
    "rounds of inspection": (
        "chance of reaching age",
        lambda age: priced()
        .cost_distribution(
            0.4, age=age, rounds=InspectionRounds((0.1, 0.3), pf_interval=0.05)
        )
        .mean,
    ),
    "a task put off": (
        UNIT,
        lambda age: priced()
        .delay_effect(age, 0.1, 0.3)
        .added_failure_probability,
    ),
    "failures found by tests": (
        "chance of reaching age",
        lambda age: failure_finding_window(
            NonRepairable(CONSTANT), [0.2], 0.4, age=age
        ).mean_unavailability,
    ),
    "a tested unit": ("cannot be up at age", under_test),
    "a first failure": ("cannot be up at age", first_failure),
}


@pytest.mark.parametrize("name", ASKED)
def test_an_age_that_none_reaches_is_refused_before_a_value_goes_wrong(name):
    """A unit of a constant rate has no memory: from any age its values are
    the same. Its chance of getting to 741 of its mean lives has lost its
    digits, and from there the values were off by a third or nan, until they
    were refused from 746 on."""
    said, ask = ASKED[name]
    np.testing.assert_allclose(ask(700.0), ask(10.0), rtol=1e-9)
    for age in (741.0, 800.0):
        with pytest.raises(ValueError, match=said):
            ask(age)


@pytest.mark.parametrize("life", [WEARS, one(WEARS)], ids=["life", "nested"])
@pytest.mark.parametrize("policy", [{}, {"every": 0.4, "resets": False}])
@pytest.mark.parametrize("age", [1.2, 1.4, 1.7])
def test_an_old_part_s_costs_simulated(life, policy, age):
    """How few of its kind are left was lost in one less it: from a hazard
    of some 37 (here 9, 57 and 583) a part never failed."""
    window, size = 0.5 / (12 * age**11), 4000
    if policy:
        policy = policy | {"since_renewal": 0.1}
    found = priced(life).cost_distribution(
        window, age=age, **policy, method="simulate", mc_samples=size, seed=1
    )
    fails = -math.expm1(-spent(12.0, age, window))
    five = 5 * math.sqrt(fails * (1 - fails) / size)
    assert abs(1 - found.failure_probabilities[0] - fails) < five


def test_the_range_of_an_old_part_s_present_value():
    """An exponential part has no memory: at 700 of its mean lives, as at 10,
    but the runs had no failure, and the range's top was 0."""
    part = priced(surv.Exponential.from_params([1.0 / 1000.0]))
    usage = UsageForecast.calendar("2026-01-01", "2026-04-01")
    young, old = (
        failures_by_period(part, usage, age=age, discount=0.05, seed=1)
        for age in (1e4, 7e5)
    )
    assert np.all(young.npv_high > 0.0)
    assert old.npv_high == pytest.approx(young.npv_high, rel=1e-9)


@pytest.mark.parametrize("dead", [0.0, 0.3])
@pytest.mark.parametrize("age", [5.0, 26.7, 40.0])
def test_a_unit_repaired_in_place_for_long_simulated(age, dead):
    """A unit as bad as old after its services and repairs has ``(age + 1)^2
    - age^2`` failures in the next 1, however many like it are dead on
    arrival: past some 708 in all since new, the runs lost them (32.7 of
    54.4 at 26.7), or it was refused."""
    services = ServicesAt((0.3, 0.6), rule="kijima2", q=1.0, in_place=True)
    life = surv.Weibull.from_params([1.0, 2.0], f0=dead)
    part = NonRepairable(life, unplanned_cost=1.0)
    asked = {"age": age, "at": services}
    edges, expected, size = np.array([0.0, 1.0]), 2 * age + 1, 4000
    exact = window_costs(part, edges, **asked).total.mean
    assert exact == pytest.approx(expected, rel=1e-9)
    drawn = window_costs(
        part, edges, **asked, method="simulate", mc_samples=size, seed=1
    ).total.mean
    assert abs(drawn - expected) < 5 * math.sqrt(expected / size)


@pytest.mark.parametrize("how", [{}, {"method": "simulate"}])
def test_a_unit_that_its_repairs_leave_without_a_life_is_refused(how):
    in_place = ServicesAt((0.3,), rule="kijima2", q=1.0, in_place=True)
    ended = NonRepairable(
        surv.Uniform.from_params([0.0, 10.0]), unplanned_cost=1.0
    )
    edges = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="passes the end of its life"):
        window_costs(ended, edges, age=12.0, at=in_place, **how)

    replaced = ServicesAt((0.3,), rule="kijima2", q=0.5, in_place=False)
    nested = NonRepairable(one(CONSTANT), unplanned_cost=1.0)
    with pytest.raises(ValueError, match="The unit is taken to work at"):
        window_costs(nested, edges, age=800.0, at=replaced, **how)
