"""Components that wear faster while another is down (`Cascade`): the rules by
hand, with lives of fixed lengths; the long run and the first failure by
hand; a load-sharing group's own answers; every exact value against the
states of random small plants followed one by one (``tied.Plant``, whose
rules are written out there); the simulation of general lives against the
same; what refuses, and what is saved."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import (
    Cascade,
    CCFGroup,
    FunctionalDependency,
    MarkovComponent,
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
    Shocks,
)
from repyability.rbd import _timeline_runs
from repyability.tests.accuracy import tied
from repyability.tests.accuracy.tied import Load, Need, Part, Plant
from repyability.tests.test_dependencies import (
    BOARD,
    PARALLEL,
    UNIT,
    E,
    W,
    compare,
    fixed,
    stepped,
)

SERIES = [("in", "drive"), ("drive", "out")]


# -- what is given ----------------------------------------------------------


@pytest.mark.parametrize(
    "given, message",
    [
        (("fan", "drive", 2), r"not one name: give \['drive'\]"),
        (("fan", [], 2), "dependents names no component"),
        (("fan", ["fan"], 2), "'fan' is among both"),
        ((["f", "g"], ["drive"], 2, 3), "whole number from 1 to 2"),
        (("fan", ["drive"], 0), "factor must be a positive, finite number"),
        (("fan", ["drive"], -2.0), "factor must be a positive"),
        (("fan", ["drive"], math.inf), "factor must be a positive, finite"),
        (("fan", ["drive"], math.nan), "factor must be a positive"),
        (("fan", ["drive"], True), "factor must be a positive"),
        (("fan", ["drive"], "stops"), "factor must be a positive"),
    ],
)
def test_a_cascade_is_checked_where_it_is_given(given, message):
    with pytest.raises(ValueError, match=message):
        Cascade(*given)


def test_a_cascade_reads_as_it_was_given():
    one = Cascade(("fan", 1), ["drive"], 3)
    assert (one.triggers, one.dependents) == ((("fan", 1),), ("drive",))
    assert (one.factor, one.k) == (3.0, 1)
    assert repr(one) == (
        "Cascade(trigger=('fan', 1), dependents=['drive'], factor=3.0)"
    )
    assert repr(Cascade(["f", "g"], ("d", "e"), 0.5, 1)) == (
        "Cascade(trigger=['f', 'g'], dependents=['d', 'e'], factor=0.5, k=1)"
    )


def pumps(*dependencies, a=UNIT, b=UNIT, **more):
    return RepairableRBD(
        PARALLEL, {"a": a, "b": b}, dependencies=dependencies, **more
    )


@pytest.mark.parametrize(
    "more, message",
    [
        ({"a": {**UNIT, "preventive": {"interval": 50.0}}}, "has scheduled"),
        ({"a": {**UNIT, "inspection": {"interval": 50.0}}}, "hidden failures"),
        ({"a": {**UNIT, "standby": {"units": 2}}}, "is a standby group"),
        (
            {"ccf_groups": [CCFGroup(["a", "b"], Shocks(0.001))]},
            "is in a common-cause group",
        ),
    ],
)
def test_only_a_unit_of_its_own_is_a_dependent(more, message):
    with pytest.raises(ValueError, match=message) as refusal:
        pumps(Cascade("b", ["a"], 2), **more)
    assert "Leave it out of the cascade's dependents" in str(refusal.value)
    # At its own speed it is as any other, and what is felt may be anything.
    pumps(Cascade("b", ["a"], 1), **more)
    if "a" in more:
        pumps(Cascade("b", ["a"], 2), b=more["a"])


def test_a_name_that_is_no_component():
    with pytest.raises(ValueError, match="'fan' is not a component"):
        pumps(Cascade("fan", ["a"], 2))


def test_a_diagram_without_repairs_takes_none():
    life = E([0.01])
    with pytest.raises(ValueError, match="first_failure_sf") as refusal:
        NonRepairableRBD(
            PARALLEL,
            {"a": life, "b": life},
            dependencies=[Cascade("a", ["b"], 2)],
        )
    assert "LoadSharingModel" in str(refusal.value)


def test_a_diagram_says_that_it_has_cascades():
    rbd = pumps(Cascade("a", ["b"], 2), FunctionalDependency("b", ["a"]))
    assert "1 functional dependency(ies)" in repr(rbd)
    assert "1 cascade(s)" in repr(rbd)
    assert "cascade" not in repr(pumps(FunctionalDependency("b", ["a"])))


# -- the rules by hand: lives of fixed lengths ------------------------------


def on_fan(factor, drive=(100.0, 5.0), fan=(60.0, 10.0), **more):
    """A drive whose fan is not drawn."""
    fan = fixed(*fan) if isinstance(fan, tuple) else fan
    others = more.pop("others", {})
    return RepairableRBD(
        SERIES,
        {"drive": fixed(*drive), "fan": fan, **others},
        dependencies=[Cascade("fan", ["drive"], factor)]
        + more.pop("dependencies", []),
        **more,
    )


def changes(rbd, end=300.0, node="drive", **more):
    """When a component changes state."""
    run = rbd.simulate_timelines(end, mc_samples=1, seed=1, **more)
    return run.components[node][0].changes.round(9).tolist()


@pytest.mark.parametrize(
    "factor, drive",
    [
        # From 60 to 70 it runs 30 h: it has run 90 at 70, and 100 at 80.
        # From 85 it runs 45 by 130, and 75 by 140; and so on.
        (3.0, [80, 85, 165, 170, 250, 255]),
        # From 60 to 70 it runs 5 h.
        (0.5, [105, 110, 220, 225]),
        # The 40 h left at 60 last 5 h. Its repair ends with the fan's.
        (8.0, [65, 70, 135, 140, 205, 210, 275, 280]),
        (1.0, [100, 105, 205, 210]),
    ],
)
def test_a_drive_and_its_fan_by_hand(factor, drive):
    rbd = on_fan(factor)
    assert changes(rbd) == drive
    assert changes(rbd, node="fan") == BOARD
    # The system has the drive while its fan is out.
    run = rbd.simulate_timelines(300.0, mc_samples=1, seed=1)
    assert run.system[0].changes.round(9).tolist() == drive
    assert stepped(rbd) == drive
    assert rbd.first_failure_sf(
        [drive[0] - 1.0, drive[0] + 1.0],
        method="simulate",
        mc_samples=2,
        seed=1,
    ).tolist() == [1.0, 0.0]


def test_two_fans_multiply_or_do_for_each_other():
    """The second fan is out from 65 to 75: with a factor each, the drive
    runs twice as fast from 60, four times from 65 to 70, and twice until
    75; and where either fan is enough, faster from 65 to 70 alone."""
    others = {"two": fixed(65.0, 10.0)}
    both = on_fan(
        2.0, others=others, dependencies=[Cascade("two", ["drive"], 2.0)]
    )
    assert changes(both, 90.0) == [75, 80]  # 60 + 10 + 20 + 10
    either = RepairableRBD(
        SERIES,
        {"drive": fixed(100.0, 5.0), "fan": fixed(60.0, 10.0), **others},
        dependencies=[Cascade(["fan", "two"], ["drive"], 4.0, k=1)],
    )
    assert changes(either, 110.0) == [85, 90]  # 65 + 20 + 15


def test_a_fan_that_is_out_for_its_supply():
    """The fan's supply is down from 30 to 40, and the fan, up but still,
    from there: the drive runs 60 h in 40, and the fan's 60 h end at 70."""
    rbd = on_fan(
        3.0,
        others={"supply": fixed(30.0, 10.0)},
        dependencies=[FunctionalDependency("supply", ["fan"])],
    )
    # Used 30 at 30, 60 at 40, 90 at 70: the supply and the fan both out
    # from 70 to 80, and the 10 h left last 3 h and 20 minutes.
    assert changes(rbd, 80.0) == [round(70 + 10 / 3, 9), round(75 + 10 / 3, 9)]


def test_a_life_that_stands_still_stands_still():
    """On a board that is down from 50 to 58, the fan out from 40 to 55:
    the drive runs 40, 30 and no more until 58, at its own speed since."""
    rbd = on_fan(
        3.0,
        fan=(40.0, 15.0),
        others={"board": fixed(50.0, 8.0)},
        dependencies=[FunctionalDependency("board", ["drive"])],
    )
    assert changes(rbd, 90.0) == [88]


def test_planned_work_on_the_fan_is_felt_too():
    """The fan is off for 2 h in each 40: 6 h of the drive's life."""
    fan = {
        **fixed(500.0, 10.0),
        "preventive": {
            "interval": 40.0,
            "policy": "block",
            "duration": surv.ExactEventTime.from_params(2.0),
        },
    }
    assert changes(on_fan(3.0, fan=fan), 200.0) == [92, 97, 189, 194]


def test_a_fan_that_waits_for_the_crew():
    """The one crew is on another job from 55 to 75, and then on the fan
    until 85: the fan is out from 60."""
    rbd = RepairableRBD(
        [("in", "drive"), ("drive", "other"), ("other", "out")],
        {
            "drive": fixed(100.0, 5.0),
            "fan": fixed(60.0, 10.0),
            "other": fixed(55.0, 20.0),
        },
        repair_crews=1,
        dependencies=[Cascade("fan", ["drive"], 1.5)],
    )
    # Used 60 at 60 and 97.5 at 85: the 2.5 left are run by 87.5.
    assert changes(rbd, 120.0) == [87.5, 92.5]


def test_a_start_from_ages_and_with_the_fan_down():
    rbd = on_fan(3.0)
    state = {"drive": NodeState(age=30.0), "fan": NodeState(age=50.0)}
    # Out from 10 to 20: 40 used at 10, 70 at 20.
    assert changes(rbd, 60.0, state=state) == [50, 55]
    # Down until 10, when 30 are used, and again from 70, when 90 are.
    state = {"fan": NodeState(alive=False)}
    assert changes(rbd, 90.0, state=state) == [
        round(70 + 10 / 3, 9),
        round(75 + 10 / 3, 9),
    ]


def test_how_old_each_is_at_the_end():
    """What a salvage by age is worth: the hours of life each has used."""

    def ages(end):
        kept = _timeline_runs.simulate(
            on_fan(3.0),
            end,
            1,
            1,
            None,
            None,
            False,
            "python",
            None,
            0,
            None,
            hidden=True,
            ages=True,
        )[2]
        return kept.round(9).tolist()[0]

    assert ages(59.0) == [59.0, 59.0]
    assert ages(65.0)[0] == 75.0
    assert ages(75.0) == [95.0, 5.0]


def test_a_nested_diagram_with_a_cascade_of_its_own():
    outer = RepairableRBD(
        [("in", "unit"), ("unit", "out")], {"unit": on_fan(3.0)}
    )
    assert stepped(outer) == stepped(on_fan(3.0))
    lives = {
        "drive": {"reliability": E([1 / 2000]), "repairability": E([1 / 40])},
        "fan": {"reliability": E([1 / 5000]), "repairability": E([1 / 100])},
    }
    inner = RepairableRBD(
        SERIES, lives, dependencies=[Cascade("fan", ["drive"], 5)]
    )
    outer = RepairableRBD(PARALLEL, {"a": inner, "b": UNIT})
    alone = inner.mean_unavailability()
    assert outer.mean_unavailability() == pytest.approx(alone / 11.0)
    # Its first failure, with the sub-system's components drawn in.
    drawn = RepairableRBD(
        [("in", "drive"), ("in", "b"), ("drive", "out"), ("b", "out")],
        {**lives, "b": UNIT},
        dependencies=[Cascade("fan", ["drive"], 5)],
    )
    assert outer.mean_time_to_first_failure() == pytest.approx(
        drawn.mean_time_to_first_failure(), rel=1e-10
    )


# -- exact values -----------------------------------------------------------


@pytest.mark.parametrize("crews", [None, 2])
def test_a_pair_of_pumps_in_the_long_run(crews):
    """UC-182's: each fails every 1,000 h, repaired in 50, and three times
    as fast left alone."""
    unit = {"reliability": E([1 / 1000]), "repairability": E([1 / 50])}
    rbd = pumps(
        Cascade("a", ["b"], 3),
        Cascade("b", ["a"], 3),
        a=unit,
        b=unit,
        repair_crews=crews,
    )
    assert rbd.mean_unavailability() == pytest.approx(0.0075 / 1.1075)
    assert 8760 * rbd.system_failure_frequency() == pytest.approx(
        0.1 / 1.1075 * 0.003 * 8760
    )
    assert rbd.mean_time_to_first_failure() == pytest.approx(0.025 / 6e-6)
    assert rbd.node_availability()["a"] == pytest.approx(1.05 / 1.1075)
    # By the failure of each, which are alike.
    by = rbd.barlow_proschan_importance()
    assert by == pytest.approx({"a": 0.5, "b": 0.5})


@pytest.mark.parametrize("crews", [None, 2])
def test_a_drive_and_its_fan_in_the_long_run(crews):
    """UC-182's: the fan is of no use to the system, and is felt."""
    rbd = RepairableRBD(
        SERIES,
        {
            "drive": {
                "reliability": E([1 / 2000]),
                "repairability": E([1 / 40]),
            },
            "fan": {
                "reliability": E([1 / 5000]),
                "repairability": E([1 / 100]),
            },
        },
        dependencies=[Cascade("fan", ["drive"], 5)],
        repair_crews=crews,
    )
    assert rbd.mean_availability() == pytest.approx(0.9789650198524953)
    failures = rbd.node_action_rates()["drive"].corrective
    assert 8760 * failures == pytest.approx(4.606660652303552)
    assert rbd.system_failure_frequency() == pytest.approx(failures)
    assert rbd.get_min_cut_sets() == {frozenset({"drive"})}
    # Until the drive first fails: up with the fan, and up without it.
    l, a, b = 1 / 2000, 1 / 5000, 1 / 100
    without = 1 / (5 * l + b)
    mean = (1 + a * without) / (l + a - a * b * without)
    assert rbd.mean_time_to_first_failure() == pytest.approx(mean)
    lasts = rbd.first_failure_sf([100.0, 5000.0])
    chain = np.array([[-l - a, a], [b, -5 * l - b]])
    values, vectors = np.linalg.eig(chain)
    right = [
        ((vectors * np.exp(values * t)) @ np.linalg.inv(vectors))[0].sum()
        for t in (100.0, 5000.0)
    ]
    assert lasts == pytest.approx(right, rel=1e-10)


def test_pumps_that_share_the_flow_are_a_load_sharing_group():
    """The guide's group, whose units each last 100 h at half the load and
    25 at the whole of it."""
    x = np.array([50.0, 100.0, 150.0, 12.5, 25.0, 37.5])
    load = np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]])
    group = RepairableRBD(
        [("in", "pumps"), ("pumps", "out")],
        {
            "pumps": {
                "reliability": surv.ExponentialAFT.fit(x, Z=load),
                "repairability": E([0.1]),
                "load_sharing": {"units": 2, "k": 1, "load": 2.0},
            }
        },
    )
    pair = pumps(Cascade("a", ["b"], 4), Cascade("b", ["a"], 4))
    assert pair.mean_unavailability() == pytest.approx(0.04 / 1.24)
    for ask in (
        lambda rbd: rbd.mean_unavailability(),
        lambda rbd: rbd.system_failure_frequency(),
        lambda rbd: rbd.point_unavailability([1.0, 10.0, 100.0]),
        lambda rbd: rbd.expected_events(50.0).system_failures,
        lambda rbd: rbd.first_failure_sf([10.0, 100.0]),
    ):
        assert ask(pair) == pytest.approx(ask(group), rel=1e-6)


def test_three_pumps_of_which_two_left_carry_half_as_much_again():
    """Alone, one carries three times the flow: with lives that go with
    the cube of it, 3.375 and 27 times as fast. (Two cascades: one of the
    others out, and both.)"""
    names = ["a", "b", "c"]
    dependencies = []
    for name in names:
        others = [other for other in names if other != name]
        dependencies += [
            Cascade(others, [name], 3.375),
            Cascade(others, [name], 27 / 3.375, k=1),
        ]
    rbd = RepairableRBD(
        [("in", n) for n in names] + [(n, "out") for n in names],
        dict.fromkeys(names, UNIT),
        dependencies=dependencies,
    )
    rate, repair = 0.01, 0.1
    one = 3 * rate / repair
    two = one * 2 * 3.375 * rate / (2 * repair)
    three = two * 27 * rate / (3 * repair)
    total = 1 + one + two + three
    assert rbd.mean_unavailability() == pytest.approx(three / total)
    assert rbd.system_failure_frequency() == pytest.approx(
        two / total * 27 * rate
    )


@pytest.mark.parametrize("seed", range(14))
def test_random_plants_against_their_states(seed):
    """With cascades among any of their parts, half of them with functional
    dependencies too, with one crew, two and one each."""
    rng = np.random.default_rng(400 + seed)
    plant = tied.loaded(tied.draw(rng), rng)
    fastest = max(part.fails for part in plant.parts.values())
    compare(plant, float(rng.uniform(0.5, 3.0)) / fastest)


@pytest.mark.parametrize("seed", range(4))
def test_random_plants_from_a_start(seed):
    rng = np.random.default_rng(500 + seed)
    plant = tied.loaded(tied.draw(rng), rng)
    fastest = max(part.fails for part in plant.parts.values())
    slow = [n for n in plant.names if plant.parts[n].mends < math.inf]
    down = (slow[int(rng.integers(len(slow)))],)
    compare(plant, float(rng.uniform(0.5, 3.0)) / fastest, down=down)


def hot_plant(crews=None):
    """a or b, both cooled by a fan that is not drawn, and then c."""
    return Plant(
        [("in", "a"), ("in", "b"), ("a", "c"), ("b", "c"), ("c", "out")],
        {
            "a": Part(1 / 300, 1 / 30),
            "fan": Part(1 / 400, 1 / 80),
            "b": Part(1 / 500, 1 / 20),
            "c": Part(1 / 2000, 1 / 25),
        },
        [],
        crews=crews,
        loads=[Load(("fan",), ("a", "b"), 4.0, 1)],
    )


def test_a_shock_that_takes_the_fans_with_limited_crews():
    """Two fans, one for each pump, that one surge fails at once."""
    plant = Plant(
        PARALLEL,
        {
            "a": Part(1 / 300, 1 / 50),
            "f": Part(1 / 400, 1 / 60),
            "b": Part(1 / 200, 1 / 40),
            "g": Part(1 / 500, 1 / 30),
        },
        [],
        crews=1,
        shocks={("f", "g"): 1 / 250},
        loads=[Load(("f",), ("a",), 5.0, 1), Load(("g",), ("b",), 3.0, 1)],
    )
    shocks = CCFGroup(["f", "g"], Shocks(1 / 250))
    compare(plant, 600.0, ccf_groups=[shocks])
    # With a crew for every job the set is no chain of plain units.
    rbd = replace(plant, crews=None).rbd(ccf_groups=[shocks])
    with pytest.raises(NotImplementedError, match="'f' is in a common-cause"):
        rbd.mean_availability()
    assert rbd.analysis_routes()["mean_availability"].route == "refused"


@pytest.mark.parametrize("crews", [None, 1])
def test_the_capacity_of_pumps_that_wear_without_their_fan(crews):
    """A fan may carry a capacity of its own, as it is in no path."""
    plant = hot_plant(crews)
    capacity = {"a": 60.0, "b": 50.0, "c": 80.0, "fan": 1.0}
    chain = plant.chain()
    run, share = chain.long_run(), {}
    for state in chain.states:
        up = plant.up(state)
        level = min(sum(capacity[n] for n in "ab" if n in up), 80.0)
        level *= "c" in up
        share[level] = share.get(level, 0.0) + run[state]
    found = plant.rbd(capacity=capacity).capacity_distribution()
    assert dict(zip(found.levels, found.probabilities)) == pytest.approx(
        share, rel=1e-10
    )


@pytest.mark.parametrize("crews", [None, 1])
def test_a_cascade_s_factor_is_a_lever(crews):
    plant = hot_plant(crews)
    rbd = plant.rbd()

    def unavailability(factor):
        moved = replace(
            plant, loads=[replace(load, factor=factor) for load in plant.loads]
        )
        return moved.chain().long_run()["system down"]

    levers = {(lever.key, lever.name): lever for lever in rbd.levers()}
    lever = levers[None, "dependencies.0.factor"]
    assert (lever.value, lever.bounds) == (4.0, (0.0, math.inf))
    moved = rbd.with_levers({(None, "dependencies.0.factor"): 2.5})
    assert moved.dependencies[0].factor == 2.5
    assert moved.mean_unavailability() == pytest.approx(
        unavailability(2.5), rel=1e-10
    )
    step = 1e-4
    slope = unavailability(4 + step) - unavailability(4 - step)
    found = rbd.parameter_sensitivity()[None]["dependencies.0.factor"]
    assert found == pytest.approx(-slope / (2 * step), rel=1e-6)
    with pytest.raises(ValueError, match="factor must be a positive"):
        rbd.with_levers({(None, "dependencies.0.factor"): 0.0})
    # Only a cascade has one, by its place among the dependencies.
    needs = FunctionalDependency("a", ["b"])
    both = pumps(needs, Cascade("b", ["a"], 2))
    names = [lever.name for lever in both.levers() if lever.key is None]
    assert names == ["dependencies.1.factor"]
    moved = both.with_levers({(None, "dependencies.1.factor"): 5.0})
    given = [needs, Cascade("b", ["a"], 5)]
    assert [repr(each) for each in moved.dependencies] == [
        repr(each) for each in given
    ]


# -- the first failure ------------------------------------------------------


@pytest.mark.parametrize("crews", [None, 1])
def test_the_first_failure_of_lives_that_wear(crews):
    """Lives and repairs of two stages: an hour without the fan takes a
    life through its stages four times as fast."""
    plant = hot_plant(crews)
    plant = replace(
        plant,
        parts={
            "a": Part(1 / 30, 1 / 5, 2, 2),
            "fan": Part(1 / 40, 1 / 60, 2, 2),
            "b": Part(1 / 90, 1 / 10, 2, 2),
            "c": Part(1 / 200, 1 / 10),
        },
    )
    rbd = plant.rbd()
    chain = plant.until_failure()
    ended = chain.follow([50, 500], 1.0).probability(lambda s: s is None)
    failed = 1.0 - rbd.first_failure_sf([50.0, 500.0])
    assert failed == pytest.approx(ended, rel=1e-7)
    assert rbd.mean_time_to_first_failure() == pytest.approx(
        plant.mean_until_failure(), rel=1e-7
    )


@pytest.mark.parametrize(
    "lives, factors, t, printed",
    [
        # A quarter and three quarters of the load, whose lives are as long
        # as a whole load's over their shares.
        (((4000, 1.5), (8000 / 3, 2.0)), (4.0, 4 / 3), 1500.0, 0.8569),
        # Half of a load of 8 each, a life at a load of L having the scale
        # 1 / (3.2387e-7 L**3.4226).
        (
            ((1 / (3.2387e-7 * 4**3.4226), 1.9239),) * 2,
            (2**3.4226,) * 2,
            8760.0,
            0.8567,
        ),
    ],
)
def test_published_pairs_that_share_a_load(lives, factors, t, printed):
    """ReliaSoft's System Analysis Reference, "Time-Dependent System
    Reliability (Analytical)", Load Sharing, and "Additional Information on
    Load Sharing", to a digit of what they print; and the integral that it
    is, over when the first of the two fails, the other's life then running
    so many times as fast."""

    def lasts(k, x):
        scale, shape = lives[k]
        return math.exp(-((x / scale) ** shape))

    def then(first, x):
        scale, shape = lives[first]
        fails = shape / scale * (x / scale) ** (shape - 1) * lasts(first, x)
        other = 1 - first
        return fails * lasts(other, x + factors[other] * (t - x))

    right = lasts(0, t) * lasts(1, t)
    right += sum(quad(lambda x, k=k: then(k, x), 0, t)[0] for k in (0, 1))
    assert right == pytest.approx(printed, abs=1.5e-4)
    pair = RepairableRBD(
        PARALLEL,
        {
            name: {"reliability": W(life), "repairability": E([1e-9 / t])}
            for name, life in zip("ab", lives)
        },
        dependencies=[
            Cascade("b", ["a"], factors[0]),
            Cascade("a", ["b"], factors[1]),
        ],
    )
    assert pair.first_failure_sf(t) == pytest.approx(right, rel=1e-4)


def test_which_factors_of_the_structure_are_followed_together():
    """What fails the system alone is up until then, and its own fan is
    not: c in series, on the fan that a or b have too."""
    plant = hot_plant()
    for loads in (
        [Load(("fan",), ("c",), 6.0, 1)],
        [Load(("fan",), ("a", "c"), 6.0, 1)],
        [Load(("c",), ("a", "b"), 6.0, 1), Load(("fan",), ("c",), 2.0, 1)],
        [Load(("a",), ("fan",), 6.0, 1), Load(("fan",), ("c",), 2.0, 1)],
        [Load(("a",), ("b",), 6.0, 1), Load(("fan",), ("a",), 0.5, 1)],
    ):
        one = replace(plant, loads=loads)
        ended = one.until_failure().follow([300], 1.0)
        assert 1.0 - one.rbd().first_failure_sf(300.0) == pytest.approx(
            ended.probability(lambda s: s is None)[0], rel=1e-9
        )
        assert one.rbd().mean_time_to_first_failure() == pytest.approx(
            one.mean_until_failure(), rel=1e-9
        )
    # Felt by none that the system needs, the fan changes nothing.
    aside = replace(
        plant,
        parts={**plant.parts, "lamp": Part(1 / 50, 1 / 10)},
        loads=[Load(("fan",), ("lamp",), 6.0, 1)],
    )
    apart = replace(plant, loads=[])
    del apart.parts["fan"]
    assert aside.rbd().mean_time_to_first_failure() == pytest.approx(
        apart.rbd().mean_time_to_first_failure(), rel=1e-12
    )


def test_a_loss_felt_from_a_chain_of_its_own_is_simulated():
    """A fan that is a Markov component: its states are not in the chain
    of the others, whose lives they change."""
    fan = MarkovComponent(
        ["on", "off"],
        {("on", "off"): 1 / 400, ("off", "on"): 1 / 80},
        up=["on"],
    )
    parts = {n: p.spec() for n, p in hot_plant().parts.items()}
    rbd = RepairableRBD(
        hot_plant().edges,
        {**parts, "fan": fan},
        dependencies=[Cascade("fan", ["a", "b"], 4)],
    )
    for name in ("mean_time_to_first_failure", "mean_availability"):
        with pytest.raises(NotImplementedError, match="a Markov component"):
            getattr(rbd, name)()
        assert rbd.analysis_routes()[name].route == "refused"
    # For the component drawn as a unit, whose first failure is exact.
    plain = hot_plant().rbd()
    runs = rbd.simulate_timelines(1500.0, mc_samples=1500, seed=3)
    lasts = float(np.mean(runs.system.first_failure > 700.0))
    right = plain.first_failure_sf(700.0)
    assert abs(lasts - right) < 4 * math.sqrt(right * (1 - right) / 1500)


# -- simulated --------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_random_plants_of_general_lives_by_simulation(seed):
    """Lives and repairs of up to three stages, dead on arrival or never
    failing by chance, with and without limited crews: each count within
    five of its standard errors."""
    rng = np.random.default_rng(600 + seed)
    plant = tied.generalised(tied.loaded(tied.draw(rng), rng), rng)
    end = float(rng.uniform(0.5, 3.0))
    end /= max(part.fails for part in plant.parts.values())
    followed = plant.chain().follow([1000], end / 1000.0)
    n = 1500
    run = plant.rbd().simulate_timelines(end, mc_samples=n, seed=seed)
    pairs = [
        (run.system.downtime, "system down"),
        (run.system.failures, "system failures"),
    ]
    for name in plant.names:
        part = run.components[name]
        pairs.append((part.downtime, ("down", name)))
        pairs.append((part.failures, ("failures", name)))
    checked = 0
    for sample, count in pairs:
        right = float(followed.count(count)[-1])
        if np.count_nonzero(sample) < 30:
            continue
        error = np.std(sample, ddof=1) / math.sqrt(n)
        assert abs(np.mean(sample) - right) < 5.0 * error + 1e-9 * right
        checked += 1
    assert checked >= 4


def test_a_pump_that_wears_is_followed_and_numba_leaves_it():
    # (test_worn_chain.py holds the values to chains written out.)
    worn = {**UNIT, "reliability": W([100.0, 2.0])}
    rbd = pumps(Cascade("b", ["a"], 3), a=worn)
    routes = rbd.analysis_routes()
    assert routes["mean_availability"].route == "numerical"
    assert "NotSettled" in routes["mean_availability"].may_refuse
    assert routes["availability"].route == "simulated"
    alone = pumps(a=worn).mean_unavailability()
    assert rbd.mean_unavailability() > 1.1 * alone
    with pytest.raises(NotImplementedError, match="lives depend on others"):
        rbd.availability(100.0, mc_samples=5, seed=1, engine="numba")


# -- what is saved ----------------------------------------------------------


def test_a_diagram_with_cascades_is_saved_and_read_back():
    plant = hot_plant()
    plant = replace(plant, needs=[Need(("fan",), ("b",), "stops", 1)])
    plant = replace(plant, loads=[Load(("fan", "c"), ("a",), 4.0, 1)])
    rbd = plant.rbd()
    saved = json.loads(json.dumps(rbd.to_dict()))
    assert saved["type"].endswith("with dependencies")
    read = RepairableRBD.from_dict(saved)
    assert [repr(d) for d in read.dependencies] == [
        "FunctionalDependency(trigger='fan', dependents=['b'], "
        "effect='stops')",
        "Cascade(trigger=['fan', 'c'], dependents=['a'], factor=4.0, k=1)",
    ]
    assert read.mean_unavailability() == rbd.mean_unavailability()
