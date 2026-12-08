"""A campaign's expected missions completed (UC-86):
``Campaign.missions_completed``, against UC-86's hand sums, closed forms
and the simulation."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import Campaign, Leg, NonRepairableRBD, PhasedMission
from repyability.rbd import _campaign_runs
from repyability.tests.catalogue import campaign_kinds
from repyability.tests.test_campaign_repairs import (
    AGES,
    FERRY,
    PARTS,
    SORTIE,
    deployment,
)


def bare() -> Campaign:
    """UC-77's campaign with no kit."""
    legs = [
        Leg("ferry out", FERRY, count=3, spares=False),
        Leg("deployed", SORTIE, count=60, every=24.0),
        Leg("ferry home", FERRY, count=3, spares=False),
    ]
    return Campaign(legs, AGES, parts=PARTS)


def by_hand(ages):
    """UC-86's sums: each mission ends needing both engines and a
    generator, the nav unit last needed before its end."""

    def engine(age, t):
        return math.exp(-(((age + t) / 2000) ** 1.5 - (age / 2000) ** 1.5))

    out, t = [], 0.0
    for count, hours, nav_before in [(3, 6.0, 0.3), (60, 3.0, 0.8)]:
        total = 0.0
        for _ in range(count):
            t += hours
            generators = 1 - (1 - math.exp(-t / 600)) ** 2
            total += (
                engine(ages.get("e1", 0.0), t)
                * engine(ages.get("e2", 0.0), t)
                * generators
                * math.exp(-(t - nav_before) / 2500)
            )
        out.append(total)
    return out


def test_the_expected_sorties_are_the_use_case_s():
    flown = bare().missions_completed()
    assert flown.method == "exact"
    for member in ("A", "C"):
        np.testing.assert_allclose(
            flown.completed[member][:2], by_hand(AGES[member]), rtol=1e-9
        )
    assert flown.completed["A"][1] == pytest.approx(51.987022, abs=5e-7)
    assert flown.completed["C"][1] == pytest.approx(54.170866, abs=5e-7)
    assert flown.completed["A"][2] == pytest.approx(2.186152, abs=5e-7)
    assert flown.every[1] == pytest.approx(157.421944, abs=5e-6)
    assert flown.missions == (3, 60, 3)


def test_with_the_repairs_they_are_exact():
    flown = deployment().missions_completed()
    assert flown.method == "exact"
    assert flown.completed["A"][1] == pytest.approx(59.808230, abs=5e-6)
    assert flown.every[1] == pytest.approx(179.468161, abs=5e-6)


def test_one_unit_flown_n_times():
    rate, hours, n = 0.002, 8.0, 25
    unit = surv.Exponential.from_params([rate])
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    campaign = Campaign(
        [Leg("leg", PhasedMission([("go", hours, one)]), count=n)],
        {"one": {}},
    )
    expected = sum(math.exp(-rate * hours * k) for k in range(1, n + 1))
    found = campaign.missions_completed().completed["one"][0]
    assert found == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name", sorted(campaign_kinds()))
def test_the_simulation_agrees_with_the_exact_values(name):
    campaign = campaign_kinds()[name]
    routes = campaign.analysis_routes()
    assert routes["missions_completed"].route == routes["failures"].route
    size = 4_000
    played = campaign.missions_completed(
        method="simulate", mc_samples=size, seed=5
    )
    if routes["missions_completed"].route != "exact":
        with pytest.raises(NotImplementedError):
            campaign.missions_completed()
        return
    exact = campaign.missions_completed()
    for member in campaign.members:
        low, high = played.intervals["completed"][member]
        # The 95% interval widened to about four standard errors.
        spread = (high - low) / 2 * (4 / 1.96)
        centre = played.completed[member]
        assert np.all(
            np.abs(exact.completed[member] - centre) <= spread + 1e-9
        )


def test_a_leg_is_completed_when_all_its_missions_are():
    campaign = deployment(every=6.0)
    runs = _campaign_runs.simulate(campaign, 2_000, 3)
    for k, leg in enumerate(campaign.legs):
        for member in campaign.members:
            np.testing.assert_array_equal(
                runs.flown[k][member] == leg.count, runs.completed[k][member]
            )


def test_the_simulated_count_with_the_kit_is_the_use_case_s():
    campaign = Campaign(
        bare().legs, AGES, stock={"engine": 1, "generator": 2}, parts=PARTS
    )
    assert campaign.analysis_routes()["missions_completed"].route == "refused"
    found = campaign.missions_completed(
        method="simulate", mc_samples=20_000, seed=628
    )
    assert found.every[1] == pytest.approx(170.2971, abs=5e-5)
    assert "CampaignMissions(simulated" in repr(found)


def test_a_unit_far_in_its_tail_keeps_its_digits():
    # A Weibull(100, 4) unit 250 old: F(250) rounds to 1, so the chance of
    # failing from there is taken from the survival function.
    model = surv.Weibull.from_params([100.0, 4.0])
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": model})
    leg = Leg("leg", PhasedMission([("go", 5.0, one)]), count=3, spares=False)
    campaign = Campaign([leg], {"one": {"a": 250.0}})

    def left(t):
        return math.exp(-(((250.0 + t) / 100) ** 4 - 2.5**4))

    expected = sum(left(5.0 * k) for k in (1, 2, 3))
    found = campaign.missions_completed().completed["one"][0]
    assert found == pytest.approx(expected, rel=1e-9)
    assert campaign.completion().leg["one"][0] == pytest.approx(
        left(15.0), rel=1e-9
    )
    assert campaign.failures().failures["one"]["a"][0] == pytest.approx(
        1 - left(15.0), rel=1e-9
    )


def test_the_missions_are_walked_one_at_a_time():
    # Memory stays linear in the missions (each place's chances over its
    # units' origins), not quadratic as when every mission's start was
    # kept: four times the missions take about four times the memory at
    # the peak, not sixteen (measured: 2,000 of UC-86's sorties take a
    # process 138 MB, as 500 do, where keeping every start took 450 MB).
    import tracemalloc

    def peak(count):
        campaign = Campaign(
            [Leg("leg", SORTIE, count=count, every=24.0, repair_time=4.0)],
            {"A": AGES["A"]},
        )
        tracemalloc.start()
        campaign.missions_completed()
        found = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return found

    peak(50)  # what is built once (plans, kept rates) out of the way
    assert peak(400) < 8 * peak(100)
