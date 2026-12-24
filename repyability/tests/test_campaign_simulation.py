"""A campaign's simulation (#628, UC-77 of the maintenance README):
against every exact value, closed forms for a kit two places share, and
the use case's plain simulation with its kit. The runs and seeds were
fixed before running."""

import json

import numpy as np
import pytest
import surpyval as surv
from scipy.stats import norm

from repyability import (
    Campaign,
    Leg,
    NonRepairableRBD,
    PhasedMission,
    StandbyModel,
)
from repyability.tests.catalogue import campaign_kinds
from repyability.tests.test_campaign import MODELS, fleet

RUNS, SEED = 40_000, 628
Z = norm.ppf(0.975)


def chance_agrees(exact, simulated, runs, what):
    """A simulated chance within four standard errors of the exact one,
    the error from the exact value."""
    exact, simulated = np.asarray(exact), np.asarray(simulated)
    error = np.sqrt(exact * (1.0 - exact) / runs)
    assert np.all(np.abs(simulated - exact) <= 4.0 * error + 1e-12), (
        what,
        exact,
        simulated,
        error,
    )


def mean_agrees(exact, simulated, band, what):
    """A simulated mean within four standard errors of the exact one, the
    error from its 95% interval."""
    exact, simulated = np.asarray(exact), np.asarray(simulated)
    error = (band[1] - band[0]) / (2.0 * Z)
    both = np.isnan(exact) & np.isnan(simulated)
    off = np.abs(simulated - exact) > 4.0 * error + 1e-9 * np.abs(exact)
    assert not np.any(off & ~both), (what, exact, simulated, error)


def against_exact(campaign, runs=RUNS, seed=SEED):
    """Every value the campaign works out exactly, against its
    simulation."""
    options = {"method": "simulate", "mc_samples": runs, "seed": seed}
    report = campaign.analysis_routes()
    checked = 0
    if report["completion"].route == "exact":
        done, played = campaign.completion(), campaign.completion(**options)
        for member in campaign.members:
            for name in ("leg", "through"):
                chance_agrees(
                    done[name][member],
                    played[name][member],
                    runs,
                    (name, member),
                )
        chance_agrees(done.every_leg, played.every_leg, runs, "every_leg")
        chance_agrees(
            done.every_through, played.every_through, runs, "every_through"
        )
        checked += 1
    if report["failures"].route == "exact":
        found, played = campaign.failures(), campaign.failures(**options)
        at, played_at = campaign.states(), campaign.states(**options)
        for member in campaign.members:
            for node in campaign.components:
                mean_agrees(
                    found.failures[member][node],
                    played.failures[member][node],
                    played.intervals["failures"][member][node],
                    ("failures", member, node),
                )
                chance_agrees(
                    at.failed[member][node],
                    played_at.failed[member][node],
                    runs,
                    ("failed", member, node),
                )
                mean_agrees(
                    at.age[member][node],
                    played_at.age[member][node],
                    played_at.intervals["age"][member][node],
                    ("age", member, node),
                )
        for part in campaign.stock:
            for name in ("demands", "issued"):
                mean_agrees(
                    found[name][part],
                    played[name][part],
                    played.intervals[name][part],
                    (name, part),
                )
            mean_agrees(
                at.stock[part],
                played_at.stock[part],
                played_at.intervals["stock"][part],
                ("stock", part),
            )
            chance_agrees(
                at.stock_distribution[part],
                played_at.stock_distribution[part],
                runs,
                ("stock_distribution", part),
            )
        np.testing.assert_array_equal(at.operated, played_at.operated)
        np.testing.assert_array_equal(at.elapsed, played_at.elapsed)
        checked += 1
    return checked


@pytest.mark.parametrize("name", sorted(campaign_kinds()))
def test_the_simulation_agrees_with_every_exact_value(name):
    expected = {
        "a kit for several places": 0,
        "a part of its own in stock": 1,
        "repairs in their window": 1,
        "repairs that can overrun": 0,
        "units dead on arrival": 1,
    }
    assert against_exact(campaign_kinds()[name]) == expected.get(name, 2)


def test_the_use_cases_fleet_without_a_kit_and_with_a_spare_of_its_own():
    assert against_exact(fleet()) == 2
    assert against_exact(fleet({"nav": 1}, members=["A"])) == 1


def test_a_kit_two_places_share_against_closed_forms():
    # Two units of constant rate, either enough, one spare between them,
    # through two periods that both swap: 'a' is served first.
    rate, t1, t2 = 1 / 500.0, 300.0, 200.0
    unit = surv.Exponential.from_params([rate])
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
    )
    campaign = Campaign(
        [Leg("one", pair, duration=t1), Leg("two", pair, duration=t2)],
        {"x": {"a": 70.0}},
        stock={"u": 1},
        parts={"a": "u", "b": "u"},
    )
    q1, q2 = -np.expm1(-rate * t1), -np.expm1(-rate * t2)
    used = 1.0 - (1.0 - q1) ** 2
    options = {"method": "simulate", "mc_samples": RUNS, "seed": SEED}
    done = campaign.completion(**options)
    assert done.method == "simulated" and done.mc_samples == RUNS
    chance_agrees(
        [1 - q1**2, 1 - q2 * (q1**2 + (1 - q1**2) * q2)],
        done.leg["x"],
        RUNS,
        "leg",
    )
    chance_agrees(
        [1 - q1**2, (1 - q1**2) * (1 - q2**2)],
        done.through["x"],
        RUNS,
        "through",
    )
    found = campaign.failures(**options)
    bands = found.intervals
    mean_agrees(
        [2 * q1, q2 * (2 - q1**2)],
        found.demands["u"],
        bands["demands"]["u"],
        "demands",
    )
    mean_agrees(
        [used, (1 - used) * (1 - (1 - q2) ** 2)],
        found.issued["u"],
        bands["issued"]["u"],
        "issued",
    )
    at = campaign.states(**options)
    chance_agrees([0.0, q2 * used], at.failed["x"]["a"], RUNS, "a failed")
    chance_agrees(
        [q1**2, q1**2 + 2 * q1 * (1 - q1) * q2 + (1 - q1) ** 2 * q2**2],
        at.failed["x"]["b"],
        RUNS,
        "b failed",
    )
    left = (1 - used) * (1 - q2) ** 2
    chance_agrees(
        [[used, 1 - used], [1 - left, left]],
        at.stock_distribution["u"],
        RUNS,
        "stock",
    )
    np.testing.assert_allclose(
        at.stock["u"], at.stock_distribution["u"][:, 1], rtol=1e-12
    )


def test_the_fleet_with_its_kit_against_the_use_cases_plain_simulation():
    # UC-77's plain simulation of the rules: 20,000 campaigns, seed 628.
    plain_runs = 20_000
    campaign = fleet({"engine": 1, "generator": 2})
    options = {"method": "simulate", "mc_samples": RUNS, "seed": SEED}
    done = campaign.completion(**options)

    def close(plain, simulated, what):
        plain, simulated = np.asarray(plain), np.asarray(simulated)
        error = np.sqrt(
            simulated * (1 - simulated) * (1 / RUNS + 1 / plain_runs)
        )
        assert np.all(np.abs(plain - simulated) <= 4.0 * error + 5e-5), (
            what,
            plain,
            simulated,
        )

    for member, own, so_far in (
        ("A", [0.9813, 0.8049, 0.8726], [0.9813, 0.7952, 0.7746]),
        ("B", [0.9789, 0.7865, 0.8734], [0.9789, 0.7749, 0.7538]),
        ("C", [0.9906, 0.8590, 0.8810], [0.9906, 0.8572, 0.8385]),
    ):
        close(own, done.leg[member], ("leg", member))
        close(so_far, done.through[member], ("through", member))
    close([0.9516, 0.5304, 0.4914], done.every_through, "every_through")
    at = campaign.states(**options)
    close(0.59145, at.stock_distribution["generator"][1, 0], "no generator")
    found = campaign.failures(**options)
    # The means, to the plain simulation's own scatter.
    assert found.demands["generator"][1] == pytest.approx(1.7607, abs=0.04)
    assert found.demands["engine"][1] == pytest.approx(0.3197, abs=0.02)
    assert at.stock["engine"][1] == pytest.approx(0.7002, abs=0.015)
    assert at.stock["generator"][1] == pytest.approx(0.5420, abs=0.025)
    # The kit helps: against the exact values without it.
    bare = fleet().completion()
    assert done.intervals["every_through"][0][-1] > bare.every_through[-1]
    # What holds in every campaign: the stock gone is the units issued.
    np.testing.assert_allclose(
        np.cumsum(found.issued["generator"]),
        2.0 - at.stock["generator"],
        atol=1e-12,
    )


def test_a_seed_gives_the_same_campaigns_to_every_method():
    campaign = fleet({"engine": 1, "generator": 2})
    options = {"method": "simulate", "mc_samples": 2000}
    first = campaign.completion(seed=3, **options)
    again = fleet({"engine": 1, "generator": 2}).completion(seed=3, **options)
    for member in "ABC":
        np.testing.assert_array_equal(first.leg[member], again.leg[member])
    other = campaign.completion(seed=4, **options)
    assert not np.array_equal(first.every_through, other.every_through)
    # The failures and states of one seed are of the completion's
    # campaigns: the stock gone is the units issued, to the last one.
    found = campaign.failures(seed=3, **options)
    at = campaign.states(seed=3, **options)
    np.testing.assert_allclose(
        np.cumsum(found.issued["engine"]), 1.0 - at.stock["engine"], atol=1e-12
    )
    # Unseeded runs differ.
    one = campaign.completion(**options)
    two = campaign.completion(**options)
    assert not np.array_equal(one.leg["A"], two.leg["A"])


def test_two_campaigns_of_one_seed_agree_in_every_method():
    kit = {"engine": 1, "generator": 2}
    options = {"method": "simulate", "mc_samples": 3000, "seed": 11}
    first, second = fleet(kit), fleet(kit)
    # Each result from a campaign of its own, in a different order.
    done = first.completion(**options)
    at = second.states(**options)
    found = fleet(kit).failures(**options)
    for other in (
        second.completion(**options),
        fleet(kit).completion(**options),
    ):
        np.testing.assert_array_equal(done.every_through, other.every_through)
        for member in "ABC":
            np.testing.assert_array_equal(done.leg[member], other.leg[member])
    again = first.states(**options)
    for part in ("engine", "generator"):
        np.testing.assert_array_equal(at.stock[part], again.stock[part])
        np.testing.assert_array_equal(
            found.issued[part], first.failures(**options).issued[part]
        )
        # They are the same campaigns: the stock gone is the units issued.
        np.testing.assert_allclose(
            np.cumsum(found.issued[part]),
            kit[part] - at.stock[part],
            atol=1e-12,
        )
    np.testing.assert_array_equal(
        at.failed["B"]["e1"], again.failed["B"]["e1"]
    )


def test_nothing_is_kept_between_calls():
    # A campaign's stock can be changed between calls: the same seed then
    # gives the changed campaign's values, not the last call's.
    campaign = fleet({"engine": 1, "generator": 2})
    options = {"method": "simulate", "mc_samples": 3000, "seed": 1}
    before = campaign.states(**options)
    assert before.stock["generator"][0] == 2.0
    campaign.stock["generator"] = 0
    after = campaign.states(**options)
    np.testing.assert_array_equal(after.stock["generator"], [0.0, 0.0, 0.0])
    assert after.failed["A"]["g1"][1] > before.failed["A"]["g1"][1]
    found = campaign.failures(**options)
    np.testing.assert_array_equal(found.issued["generator"], [0.0, 0.0, 0.0])
    fresh = fleet({"engine": 1}).states(**options)
    np.testing.assert_array_equal(
        after.failed["A"]["g1"], fresh.failed["A"]["g1"]
    )
    np.testing.assert_array_equal(after.stock["engine"], fresh.stock["engine"])
    assert not any("kept" in name for name in vars(campaign))


def test_a_far_tail_keeps_its_digits():
    # A unit that has all but certainly failed by its age: the life left
    # is drawn through isf(u R(age)), where qf(1 - u R(age)) is qf(1).
    from repyability.rbd._sampling import lives_left

    rate, age = 1 / 10.0, 600.0
    unit = surv.Exponential.from_params([rate])
    assert float(unit.sf(age)) < 1e-25
    u = np.array([0.9, 0.5, 0.01])
    np.testing.assert_allclose(
        lives_left(unit, age, u), -np.log(u) / rate, rtol=1e-9
    )


def test_the_intervals_are_laid_out_as_the_values():
    campaign = fleet({"engine": 1, "generator": 2})
    options = {"method": "simulate", "mc_samples": 4000, "seed": 9}
    done = campaign.completion(confidence=0.9, **options)
    assert done.confidence == 0.9
    wide = campaign.completion(confidence=0.99, **options)
    for name in ("leg", "through"):
        for member in "ABC":
            low, high = done.intervals[name][member]
            assert np.all(low <= done[name][member])
            assert np.all(done[name][member] <= high)
            wider = wide.intervals[name][member]
            assert np.all(wider[0] <= low) and np.all(high <= wider[1])
    low, high = done.intervals["every_through"]
    assert np.all(low < done.every_through) and np.all(
        done.every_through < high
    )
    found = campaign.failures(**options)
    assert found.confidence == 0.95
    low, high = found.intervals["failures"]["A"]["g1"]
    assert np.all(low <= found.failures["A"]["g1"])
    assert np.all(found.failures["A"]["g1"] <= high)
    assert set(found.intervals) == {"failures", "demands", "issued"}
    at = campaign.states(**options)
    assert set(at.intervals) == {"failed", "age", "stock"}
    assert at.stock_distribution["generator"].shape == (3, 3)
    np.testing.assert_allclose(
        at.stock_distribution["engine"].sum(axis=1), 1.0
    )
    for result in (done, found, at):
        text = json.dumps(result.to_dict()).replace("NaN", "null")
        read = json.loads(text)
        assert read["method"] == "simulated" and read["mc_samples"] == 4000
    assert "CampaignCompletion(simulated" in repr(done)
    # An exact result has none.
    bare = fleet().completion()
    assert (bare.intervals, bare.mc_samples, bare.confidence) == (None,) * 3


def test_the_simulation_s_arguments_are_checked():
    campaign = fleet({"engine": 1, "generator": 2})
    bare = fleet()
    for method in ("completion", "failures", "states"):
        call = getattr(campaign, method)
        with pytest.raises(ValueError, match="method must be 'exact' or"):
            call(method="simulated")
        with pytest.raises(ValueError, match="mc_samples must be"):
            call("simulate", mc_samples=0)
        with pytest.raises(ValueError, match="mc_samples must be"):
            call("simulate", mc_samples=1)
        with pytest.raises(ValueError, match="confidence must be in"):
            call("simulate", mc_samples=10, confidence=1.0)
        with pytest.raises(TypeError, match="seed must be"):
            call("simulate", mc_samples=10, seed=1.5)
        with pytest.raises(TypeError, match="mc_samples"):
            call("simulate", n_simulations=10)
        # The exact method takes none of the simulation's options.
        exact = getattr(bare, method)
        for option in ({"mc_samples": 10}, {"seed": 1}, {"confidence": 0.9}):
            with pytest.raises(ValueError, match="only with\\s+method="):
                exact(**option)
        # A refusal of the exact value says how to simulate it.
        with pytest.raises(NotImplementedError, match='method="simulate"'):
            call()


def test_a_life_that_cannot_be_drawn_is_refused_by_name():
    spare = StandbyModel([MODELS["g1"], MODELS["g2"]])
    assert not hasattr(spare, "qf")
    system = NonRepairableRBD(
        [("s", "power"), ("power", "nav"), ("nav", "t")],
        {"power": spare, "nav": MODELS["nav"]},
    )
    campaign = Campaign([Leg("run", system, duration=50.0)], {"x": {}})
    with pytest.raises(NotImplementedError, match="component 'power'"):
        campaign.completion("simulate", mc_samples=100, seed=1)
    # Its exact values need no draws.
    assert 0.0 < campaign.completion().campaign["x"] < 1.0


def test_units_most_of_which_never_fail_are_drawn():
    """A life with no median, as six in ten units never fail, was refused as
    one that cannot be drawn."""
    life = surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.4)
    rbd = NonRepairableRBD([("s", "x"), ("x", "t")], {"x": life})
    leg = Leg("leg", PhasedMission([("fly", 500.0, rbd)]), count=2)
    campaign = Campaign([leg], {"m": {}, "old": {"x": 1000.0}})
    done = campaign.completion(method="simulate", mc_samples=RUNS, seed=SEED)
    # Of the old one's kind, those that fail and have not yet: 0.4 / e.
    left = 0.4 * np.exp(-1.0) / (0.4 * np.exp(-1.0) + 0.6)
    right = {
        "m": 1.0 - 0.4 * -np.expm1(-1.0),
        "old": 1.0 - left * -np.expm1(-3.0),
    }
    for member, exact in right.items():
        assert campaign.completion().campaign[member] == pytest.approx(exact)
        chance_agrees(exact, done.campaign[member], RUNS, member)


def test_units_that_all_last_as_long_are_drawn():
    """A fixed life's own inverse survival function raises, and so did the
    simulation."""
    life = surv.ExactEventTime.from_params([10.0])
    rbd = NonRepairableRBD([("s", "x"), ("x", "t")], {"x": life})
    leg = Leg("leg", PhasedMission([("fly", 4.0, rbd)]), count=2)
    campaign = Campaign([leg], {"new": {}, "old": {"x": 3.0}})
    done = campaign.completion(method="simulate", mc_samples=50, seed=SEED)
    assert done.campaign == {"new": 1.0, "old": 0.0}


@pytest.mark.parametrize("c", [1e-6, 1e6])
def test_the_simulation_does_not_depend_on_the_unit(c):
    kit = {"engine": 1, "generator": 2}
    options = {"method": "simulate", "mc_samples": 3000, "seed": 5}
    one, other = fleet(kit), fleet(kit, c=c)
    done, scaled = one.completion(**options), other.completion(**options)
    for member in "ABC":
        np.testing.assert_allclose(
            scaled.through[member], done.through[member], atol=2 / 3000
        )
    at, at_scaled = one.states(**options), other.states(**options)
    np.testing.assert_allclose(
        at_scaled.stock["generator"], at.stock["generator"], atol=2 / 3000
    )
    np.testing.assert_allclose(
        at_scaled.age["A"]["g1"], at.age["A"]["g1"] * c, rtol=1e-3
    )


def test_a_life_too_short_for_the_clock_is_not_dead_on_arrival():
    """A repaired unit of a life so steep that some last less than the
    clock's last digit: they fail in the next mission, not as they are
    fitted, so the leg ends with every place filled."""
    steep = surv.Gamma.from_params([0.1, 1e-3])
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": steep})
    mission = PhasedMission([("fly", 100.0, rbd)])
    leg = Leg("leg", mission, count=1, every=300.0, repair_time=1.0)
    campaign = Campaign([leg], {"one": {"a": 0.0}})
    found = campaign.states(method="simulate", mc_samples=20_000, seed=1)
    assert found.failed["one"]["a"][0] == 0.0
