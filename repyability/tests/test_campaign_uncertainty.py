"""How sure a campaign's values are, from the fits of its components' lives
(UC-151 of the maintenance README): the ranges over draws of the parameters,
against closed forms and campaigns built here from the lives of a draw."""

import json

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv

from repyability import (
    Campaign,
    Leg,
    NonRepairableRBD,
    PhasedMission,
    UncertaintyResult,
)
from repyability.rbd import routes
from repyability.tests.test_mission_uncertainty import Known, fitted

E = surv.Exponential.from_params
W = surv.Weibull.from_params
#: Each method, and the fields of its result it gives the ranges of.
RANGES = {
    "completion": ("leg", "through", "every_leg", "every_through"),
    "missions_completed": ("completed", "every"),
    "failures": ("failures", "demands", "issued"),
}


def campaign(kind, unit=W([400.0, 1.6]), steady=E([1 / 900.0])):
    """Two members of two like units and a third in line, through three
    legs: with no stock, a part of its own in stock, or repairs."""
    lives = {"a": unit, "b": unit, "c": steady}
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")], lives
    )
    line = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit, "b": unit}
    )
    run = PhasedMission([("start", 0.5, line), ("run", 7.5, pair)])
    repairs = {"repair_time": 2.0} if kind == "repairs" else {}
    legs = [
        Leg("out", run, count=2, spares=False),
        Leg("work", run, count=6, every=24.0, **repairs),
        Leg("season", pair, duration=100.0, duty=0.4),
    ]
    ages = {"one": {"a": 150.0, "c": 20.0}, "two": {"b": 90.0}}
    if kind == "a kit":
        return Campaign(
            legs, ages, stock={"unit": 2}, parts={"a": "unit", "b": "unit"}
        )
    if kind == "a part of its own":
        return Campaign(legs, {"one": ages["one"]}, stock={"c": 2})
    return Campaign(legs, ages)


def flat(values, prefix=()):
    """Each array of a nested dict, by its path of keys."""
    if not isinstance(values, dict):
        return {prefix: values}
    out = {}
    for key, value in values.items():
        out.update(flat(value, (*prefix, key)))
    return out


def one_unit(life, *legs):
    """One component, flown for each of ``legs`` (count, hours)."""
    unit = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    return Campaign(
        [
            Leg(f"leg {j}", PhasedMission([("run", h, unit)]), count=n)
            for j, (n, h) in enumerate(legs)
        ],
        members={"one": {}},
    )


# -- each draw is the campaign with its lives --------------------------


@pytest.mark.parametrize("name", RANGES)
@pytest.mark.parametrize("kind", ["no stock", "a part of its own", "repairs"])
def test_each_draw_is_the_campaign_built_with_its_lives(kind, name):
    given = campaign(kind)
    built = campaign(kind, W([250.0, 1.3]), E([1 / 300.0]))
    known = {
        ("a", "b"): {"alpha": Known(250.0), "beta": Known(1.3)},
        "c": {"failure_rate": Known(1 / 300.0)},
    }
    ranges = getattr(given, f"{name}_uncertainty")
    if name == "completion" and kind != "no stock":
        with pytest.raises(NotImplementedError):
            ranges(known)
        return
    found = ranges(known, n_draws=2, seed=0)
    ours, right = getattr(given, name)(), getattr(built, name)()
    assert type(found) is type(ours) and found.method == "exact"
    assert tuple(found.uncertainty) == RANGES[name]
    for field in RANGES[name]:
        spread = flat(found.uncertainty[field])
        nominal, drawn = flat(getattr(ours, field)), flat(
            getattr(right, field)
        )
        assert list(spread) == list(nominal) == list(drawn)
        # The values themselves are the campaign's own.
        for key, value in flat(getattr(found, field)).items():
            np.testing.assert_array_equal(value, nominal[key])
        for key, result in spread.items():
            assert isinstance(result, UncertaintyResult)
            assert result.band == "given" and result.n_draws == 2
            np.testing.assert_array_equal(result.nominal, nominal[key])
            np.testing.assert_allclose(
                result.samples, [drawn[key]] * 2, rtol=1e-12
            )
    # And the campaign is as it was.
    again = getattr(given, name)()
    for field in RANGES[name]:
        for key, value in flat(getattr(again, field)).items():
            np.testing.assert_array_equal(
                value, flat(getattr(ours, field))[key]
            )


# -- closed forms ------------------------------------------------------


def test_the_ranges_of_one_unit_are_its_rate_s():
    # Fitted to n failures, the log of its rate is normal about its
    # estimate with a standard deviation of 1 / sqrt(n), and each value
    # moves one way with the rate.
    mean, n = 1000.0, 40
    given = one_unit(fitted(mean, n), (5, 8.0), (3, 20.0))
    levels = np.array([5.0, 50.0, 95.0])
    rates = np.exp(st.norm.ppf(levels / 100.0) / np.sqrt(n))[:, None] / mean
    options = {"n_draws": 2048, "seed": 3, "sampling": "sobol"}
    ends = np.array([40.0, 100.0])

    def close(result, right):
        # As in test_the_range_of_one_unit_is_its_rate_s, of 2,048 points.
        np.testing.assert_allclose(result.percentile(levels), right, rtol=1e-3)
        assert result.band == "confidence" and not np.any(result.undefined)

    done = given.completion_uncertainty(**options)
    works = np.exp(-rates[::-1] * ends)
    for field in ("through", "leg"):
        close(done.uncertainty[field]["one"], works)
        close(done.uncertainty[f"every_{field}"], works)
    np.testing.assert_allclose(done.through["one"], np.exp(-ends / mean))

    flown = given.missions_completed_uncertainty(**options)
    starts, hours, counts = (0.0, 40.0), (8.0, 20.0), (5, 3)
    expected = np.column_stack(
        [
            sum(
                np.exp(-rates[::-1, 0] * (start + (k + 1) * h))
                for k in range(count)
            )
            for start, h, count in zip(starts, hours, counts)
        ]
    )
    close(flown.uncertainty["completed"]["one"], expected)
    close(flown.uncertainty["every"], expected)

    failed = given.failures_uncertainty(**options)
    first = -np.expm1(-rates[:, 0] * 40.0)
    second = np.exp(-rates[:, 0] * 40.0) * -np.expm1(-rates[:, 0] * 60.0)
    lost = np.column_stack([first, second])
    close(failed.uncertainty["demands"]["a"], lost)
    close(failed.uncertainty["failures"]["one"]["a"], lost)
    assert np.all(failed.uncertainty["issued"]["a"].samples == 0.0)


def test_the_members_share_the_draws():
    # One design: a draw gives every member the same lives, so what is not
    # known of them does not average out over the fleet.
    given = campaign("no stock", fitted(400.0, 20), fitted(900.0, 12))
    options = {"n_draws": 30, "seed": 1}
    done = given.completion_uncertainty(**options).uncertainty
    fleet = np.prod([r.samples for r in done["through"].values()], axis=0)
    np.testing.assert_allclose(
        done["every_through"].samples, fleet, rtol=1e-12
    )
    flown = given.missions_completed_uncertainty(**options).uncertainty
    np.testing.assert_allclose(
        flown["every"].samples,
        sum(r.samples for r in flown["completed"].values()),
        rtol=1e-12,
    )
    # The same seed, the same lives: a leg of one mission is completed as
    # often as its missions are.
    np.testing.assert_allclose(
        flown["completed"]["two"].samples[:, 2],
        done["leg"]["two"].samples[:, 2],
        rtol=1e-12,
    )
    failed = given.failures_uncertainty(**options).uncertainty
    for part in "abc":
        np.testing.assert_allclose(
            failed["demands"][part].samples,
            sum(r[part].samples for r in failed["failures"].values()),
            rtol=1e-12,
        )


def test_components_of_one_fit_are_drawn_alike():
    life = fitted(400.0, 16)
    given = campaign("no stock", life, E([1 / 900.0]))
    options = {"n_draws": 20, "seed": 4}
    alike = given.failures_uncertainty(**options).uncertainty["failures"]
    named = given.failures_uncertainty({("a", "b"): "fit"}, **options)
    np.testing.assert_array_equal(
        alike["two"]["a"].samples,
        named.uncertainty["failures"]["two"]["a"].samples,
    )
    # Exponential, both units of either member fail alike, draw by draw.
    np.testing.assert_allclose(
        alike["one"]["a"].samples, alike["two"]["b"].samples, rtol=1e-9
    )
    apart = given.failures_uncertainty({"a": "fit", "b": "fit"}, **options)
    lost = apart.uncertainty["failures"]["two"]
    assert not np.allclose(lost["a"].samples, lost["b"].samples)


# -- what comes back ---------------------------------------------------


def test_the_results_go_through_json_with_their_unit():
    lives = 1000.0 * -np.log(1.0 - (np.arange(20) + 0.5) / 20)
    given = one_unit(surv.Exponential.fit(lives, unit="hours"), (2, 8.0))
    for name, fields in RANGES.items():
        found = getattr(given, f"{name}_uncertainty")(n_draws=3, seed=0)
        assert found.model_unit == "hours"
        saved = json.loads(json.dumps(found.to_dict()))
        assert list(saved["uncertainty"]) == list(fields)
        for key, result in flat(found.uncertainty).items():
            assert result.model_unit == "hours"
            kept = saved["uncertainty"]
            for step in key:
                kept = kept[step]
            assert kept["samples"] == result.samples.tolist()
            assert kept["band"] == "confidence"
        # Without the ranges, there are none.
        assert getattr(given, name)().uncertainty is None
        assert repr(found) == repr(getattr(given, name)())


# -- refusals ----------------------------------------------------------


@pytest.mark.parametrize("name", RANGES)
def test_what_is_simulated_is_refused_with_the_way_round(name):
    given = campaign("a kit", fitted(400.0, 20))
    with pytest.raises(NotImplementedError) as refusal:
        getattr(given, f"{name}_uncertainty")()
    message = str(refusal.value)
    assert "draw the lives yourself and simulate a campaign" in message
    route = given.analysis_routes()[f"{name}_uncertainty"]
    assert route.route == "refused" and route.reason == message


def test_the_completion_with_repairs_is_refused_and_the_counts_are_not():
    given = campaign("repairs", fitted(400.0, 20))
    report = given.analysis_routes()
    assert report["completion_uncertainty"].route == "refused"
    with pytest.raises(NotImplementedError, match="draw the lives yourself"):
        given.completion_uncertainty()
    for name in ("missions_completed", "failures"):
        assert report[f"{name}_uncertainty"].route == "simulated"
        found = getattr(given, f"{name}_uncertainty")(n_draws=2, seed=0)
        assert found.uncertainty


@pytest.mark.parametrize("name", RANGES)
def test_a_campaign_with_no_fit_says_what_to_give(name):
    given = campaign("no stock")
    ranges = getattr(given, f"{name}_uncertainty")
    with pytest.raises(routes.Refused, match="give the uncertain nodes"):
        ranges()
    route = given.analysis_routes()[f"{name}_uncertainty"]
    assert route.route == "simulated"
    assert "Given no uncertainty, it refuses" in route.reason
    with pytest.raises(ValueError, match="'x' in uncertainty is not"):
        ranges({"x": "fit"})
    with pytest.raises(ValueError, match="n_draws"):
        ranges({"c": {"failure_rate": Known(0.001)}}, n_draws=0)
    with pytest.raises(TypeError, match="n_draws"):
        ranges(mc_samples=100)
