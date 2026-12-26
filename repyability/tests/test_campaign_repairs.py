"""A campaign's repairs between missions (UC-83): ``Leg(repair_time=)``,
its rules in ``_campaign_play.play``, against UC-83's hand-worked values,
closed forms and a plain simulation written here."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    Campaign,
    Leg,
    NodeState,
    NonRepairableRBD,
    PhasedMission,
)

ENGINE = surv.Weibull.from_params([2000.0, 1.5])
GENERATOR = surv.Exponential.from_params([1 / 600.0])
NAV = surv.Exponential.from_params([1 / 2500.0])
MODELS = {"e1": ENGINE, "e2": ENGINE, "g1": GENERATOR, "g2": GENERATOR}
MODELS["nav"] = NAV
AGES = {
    "A": {"e1": 300.0, "e2": 300.0, "g1": 100.0, "g2": 400.0, "nav": 500.0},
    "B": {"e1": 1200.0, "e2": 50.0, "nav": 2000.0},
    "C": {"g1": 800.0, "g2": 800.0},
}
PARTS = {"e1": "engine", "e2": "engine", "g1": "generator"}
PARTS["g2"] = "generator"


def diagram(edges):
    used = {n for edge in edges for n in edge} - {"s", "t"}
    return NonRepairableRBD(edges, {n: MODELS[n] for n in used})


BOTH = diagram(
    [
        ("s", "e1"),
        ("e1", "e2"),
        ("e2", "g1"),
        ("e2", "g2"),
        ("g1", "t"),
        ("g2", "t"),
    ]
)
EITHER = diagram(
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
    ]
)
FERRY = PhasedMission(
    [("take-off", 0.2, BOTH), ("cruise", 5.5, EITHER), ("landing", 0.3, BOTH)]
)
SORTIE = PhasedMission(
    [("take-off", 0.2, BOTH), ("task", 2.0, EITHER), ("recovery", 0.8, BOTH)]
)


def deployment(every: float = 24.0) -> Campaign:
    """UC-83's campaign: UC-77's, no kit, the deployed leg repaired."""
    legs = [
        Leg("ferry out", FERRY, count=3, spares=False),
        Leg("deployed", SORTIE, count=60, every=every, repair_time=4.0),
        Leg("ferry home", FERRY, count=3, spares=False),
    ]
    return Campaign(legs, AGES, parts=PARTS)


def close(simulated, exact, size, spread):
    """Within four standard errors."""
    assert abs(simulated - exact) <= 4 * spread / math.sqrt(size)


def test_the_failures_are_the_use_case_s():
    campaign = deployment()
    assert campaign.analysis_routes()["failures"].route == "exact"
    found = campaign.failures()
    rate = 1 / 600.0
    once = 1 - math.exp(-3 * rate)
    expected = math.exp(-18 * rate) * once + 59 * once
    assert found.failures["A"]["g1"][1] == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(0.299104, abs=5e-7)
    # Every unit whole again for the ferry home.
    for member in AGES:
        for g in ("g1", "g2"):
            assert found.failures[member][g][2] == pytest.approx(
                1 - math.exp(-18 * rate), rel=1e-12
            )
    assert found.demands["generator"][1] == pytest.approx(1.794623, abs=5e-7)
    assert found.failures["B"]["e1"][1] == pytest.approx(0.103688, abs=5e-7)
    at = campaign.states()
    for member in AGES:
        for node in MODELS:
            assert at.failed[member][node][1] == 0.0


def test_the_exact_values_against_the_simulation():
    campaign = deployment()
    size = 20_000
    exact = campaign.failures()
    simulated = campaign.failures(method="simulate", mc_samples=size, seed=7)
    for member in AGES:
        for node in MODELS:
            for k in range(3):
                close(
                    simulated.failures[member][node][k],
                    exact.failures[member][node][k],
                    size,
                    math.sqrt(exact.failures[member][node][k]) + 1e-3,
                )
    states = campaign.states()
    drawn = campaign.states(method="simulate", mc_samples=size, seed=7)
    for k in range(3):
        p = states.failed["B"]["e1"][k]
        close(drawn.failed["B"]["e1"][k], p, size, math.sqrt(p * (1 - p)))


def test_in_the_surge_ready_is_the_chance_nothing_failed():
    # No 4 h job is done in a 3 h window, so every window closes empty
    # only if nothing has failed by the deployed leg's end (198 h).
    campaign = deployment(every=6.0)
    routes = campaign.analysis_routes()
    assert routes["failures"].route == routes["states"].route == "refused"
    size = 20_000
    done = campaign.completion(method="simulate", mc_samples=size, seed=628)

    def weibull(age):
        return ((age + 198) / 2000) ** 1.5 - (age / 2000) ** 1.5

    exponent = {
        member: sum(weibull(AGES[member].get(e, 0.0)) for e in ("e1", "e2"))
        + 2 * 198 / 600
        + 198 / 2500
        for member in AGES
    }
    for member, value in exponent.items():
        p = math.exp(-value)
        close(done.ready[member][1], p, size, math.sqrt(p * (1 - p)))
        assert done.ready[member][0] == done.ready[member][2] == 1.0
    assert math.exp(-exponent["A"]) == pytest.approx(0.418319, abs=5e-7)


def test_exponential_units_from_new_complete_with_the_sorties_product():
    # Each sortie starts new and the units have no memory: the leg's
    # sorties are independent, R^60.
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {
            "a": GENERATOR,
            "b": GENERATOR,
            "c": surv.Exponential.from_params([1 / 300.0]),
        },
    )
    mission = PhasedMission([("go", 3.0, pair)])
    campaign = Campaign(
        [Leg("leg", mission, count=60, every=24.0, repair_time=4.0)],
        {"one": {}},
    )
    size = 20_000
    done = campaign.completion(method="simulate", mc_samples=size, seed=3)
    p = mission.reliability() ** 60
    close(done.leg["one"][0], p, size, math.sqrt(p * (1 - p)))
    assert done.ready["one"][0] == 1.0


def plain(size: int, seed: int):
    """A plain simulation of a Weibull series pair over 10 missions of 8
    h, every 12 h, each job 3 h (so a second job overruns): the share of
    campaigns completing the leg, the mean failures of ``a`` and the
    share of campaigns whose windows all closed empty."""
    model = surv.Weibull.from_params([60.0, 1.8])
    rng = np.random.default_rng(seed)
    completed = ready = failures_a = 0
    for _ in range(size):
        fails = {n: float(model.qf(rng.random())) for n in "ab"}
        owed = {"a": math.nan, "b": math.nan}
        ok = whole = True
        now = 0.0
        for _ in range(10):
            end = now + 8.0
            if min(fails.values()) <= end:
                ok = False
            failures_a += now < fails["a"] <= end
            now = end
            budget = 4.0
            going = [n for n in "ab" if not math.isnan(owed[n])]
            for n in going + [n for n in "ab" if n not in going]:
                if fails[n] > now or budget <= 0.0:
                    continue
                need = owed[n] if not math.isnan(owed[n]) else 3.0
                if need <= budget:
                    budget -= need
                    owed[n] = math.nan
                    fails[n] = now + float(model.qf(rng.random()))
                else:
                    owed[n] = need - budget
                    budget = 0.0
            whole &= all(fails[n] > now for n in "ab")
        completed += ok
        ready += whole
    return completed / size, failures_a / size, ready / size


def test_the_simulation_against_a_plain_one():
    model = surv.Weibull.from_params([60.0, 1.8])
    series = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": model, "b": model}
    )
    mission = PhasedMission([("go", 8.0, series)])
    campaign = Campaign(
        [Leg("leg", mission, count=10, every=12.0, repair_time=3.0)],
        {"one": {}},
    )
    size = 20_000
    done = campaign.completion(method="simulate", mc_samples=size, seed=11)
    found = campaign.failures(method="simulate", mc_samples=size, seed=11)
    completed, failures_a, ready = plain(size, 12)
    for ours, theirs in [
        (done.leg["one"][0], completed),
        (done.ready["one"][0], ready),
    ]:
        close(ours, theirs, size, 2 * math.sqrt(theirs * (1 - theirs)))
    close(found.failures["one"]["a"][0], failures_a, size, 2 * 1.0)
    assert 0.05 < ready < 0.95  # the overruns are exercised


def test_hand_off_repairs_one_job_at_a_time():
    unit = surv.Exponential.from_params([0.01])
    series = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit, "b": unit}
    )
    mission = PhasedMission([("go", 8.0, series)])
    leg = Leg("leg", mission, count=3, every=24.0, repair_time=10.0)
    campaign = Campaign([leg], {"one": {}})
    # Both fail in the first mission: a is repaired in the first window
    # (10 of 16 h), b's job takes the 6 h left and 4 h of the next, so b
    # misses the second mission and is new for the third.
    after = campaign.hand_off("leg", failed={"one": {"a": 4.0, "b": 5.0}})
    assert after.members["one"]["a"] == NodeState(age=16.0)
    assert after.members["one"]["b"] == NodeState(age=8.0)
    # Failed in the last mission, with 10 h of work for 16 h: repaired.
    late = campaign.hand_off("leg", failed={"one": {"a": 20.0}})
    assert late.members["one"]["a"] == NodeState(age=0.0)
    # Two failed in the last: b's job is open at the leg's end, dropped.
    both = campaign.hand_off("leg", failed={"one": {"a": 20.0, "b": 23.0}})
    assert both.members["one"]["a"] == NodeState(age=0.0)
    assert both.members["one"]["b"] == NodeState(age=23.0, alive=False)


def test_a_leg_s_repairs_are_checked():
    unit = surv.Exponential.from_params([0.01])
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    mission = PhasedMission([("go", 8.0, one)])
    with pytest.raises(ValueError, match="no time between the missions"):
        Leg("leg", mission, count=3, repair_time=1.0)
    with pytest.raises(ValueError, match="positive"):
        Leg("leg", mission, count=3, every=24.0, repair_time=0.0)
    with pytest.raises(ValueError, match="a period has no missions"):
        Leg("leg", one, duration=10.0, repair_time=1.0)
    leg = Leg("leg", mission, count=3, every=24.0, repair_time=2.0)
    assert leg.repair_time == 2.0
    assert "repairing 2 a job" in repr(leg)


def test_the_completion_with_repairs_refuses_exactly():
    with pytest.raises(NotImplementedError, match="repair them"):
        deployment().completion()


def test_a_window_that_jobs_fill_exactly_is_judged_alike():
    # 4 x 0.3 is not 1.2 to the last bit: the routes and the play take
    # the jobs from the window by the same subtraction, so they agree.
    unit = surv.Exponential.from_params([0.01])
    nodes = "abcd"
    edges = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "d"), ("d", "t")]
    series = NonRepairableRBD(edges, {n: unit for n in nodes})
    mission = PhasedMission([("go", 0.5, series)])
    leg = Leg("leg", mission, count=1, every=1.7, repair_time=0.3)
    campaign = Campaign([leg], {"one": {}})
    exact = campaign.analysis_routes()["states"].route == "exact"
    after = campaign.hand_off(
        "leg", failed={"one": {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}}
    )
    repaired = all(state.alive for state in after.members["one"].values())
    assert exact == repaired
