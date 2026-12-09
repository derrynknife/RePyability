"""Expected failures worked out as themselves (#237): the first failure's
chance from the life's own CDF, not one less its survival, and the later
units' renewals formed without a "u - 1", their failures held to a true
bound where they are read. Each against an exact reference: closed forms,
an exact renewal sum, or values worked out with mpmath at 40 digits and
recorded here."""

import numpy as np
import pytest
import surpyval as surv
from scipy.special import gammainc

from repyability import NodeState, NonRepairable, RepairableRBD
from repyability.rbd import _curves

W, E = surv.Weibull.from_params, surv.Exponential.from_params


def unit_events(part, horizon, state=None):
    rbd = RepairableRBD([("s", "u"), ("u", "t")], {"u": part})
    states = _curves._states(rbd, state, set())
    curves = _curves._availability_curves(
        rbd, horizon, set(), counts=True, state=states
    )
    return curves["u"].unit_events


def test_a_lognormal_from_new_counts_its_tiny_failures_to_their_digits():
    # LogNormal(7, 0.8)'s CDF by mpmath (40 digits). The later units add
    # at most F1 q / (1 - q), q at most F: the bound keeps the grid's
    # rounding (about 1e-16 of the largest count) off them.
    part = NonRepairable(
        surv.LogNormal.from_params([7.0, 0.8]), time_to_replace=E([0.1])
    )
    t = np.array([1e-9, 1e-3, 1.0, 10.0])
    expected = np.array(
        [
            1.9386357739556933e-263,
            5.3880381342886733e-68,
            1.0667637375474858e-18,
            2.1558510797705501e-9,
        ]
    )
    # The horizon of 10,000 sets the grid; the windows are its first cells.
    got = part.failures(np.append(t, 10_000.0), 0.0).expected_failures[:-1]
    # Exact to q / (1 - q) of itself, q at most F (and to the life's own
    # CDF, here good to about 1e-13): every digit over the
    # shortest windows, and within F^2 / (1 - F) over 10 hours.
    np.testing.assert_allclose(got[:3], expected[:3], rtol=1e-12, atol=0.0)
    assert expected[3] <= got[3] <= expected[3] * (1.0 + 2.2e-9)


def test_a_weibull_from_new_against_its_closed_form():
    # 1 - exp(-(t / 500)^1.5), by mpmath.
    part = NonRepairable(W([500.0, 1.5]), time_to_replace=E([0.5]))
    got = part.failures(np.array([1e-6, 1e-3, 1.0]), 0.0).expected_failures
    first = np.array(
        [8.9442719099987588e-14, 2.8284271207461901e-9, 8.943871921924588e-5]
    )
    np.testing.assert_allclose(got[:2], first[:2], rtol=1e-12, atol=0.0)
    # Over 1 hour a later unit may add up to F^2 / (1 - F) more.
    bound = first[2] * first[2] / (1.0 - first[2])
    assert first[2] <= got[2] <= first[2] + bound


def test_a_weibull_from_an_age_against_its_closed_form():
    # 1 - exp(-(H(100 + t) - H(100))), by mpmath. Over 1e-9 the chance
    # moves F(100) = 0.086 only in its last digits, and keeps the digits
    # the difference keeps: eps F(a) / dF, 1.4e-5 here (1.7e-4 on one
    # less the survival's ratio).
    part = NonRepairable(W([500.0, 1.5]), time_to_replace=E([0.5]))
    got = part.failures(np.array([1e-9, 1e-3]), 100.0).expected_failures
    assert got[0] == pytest.approx(1.3416407865023279e-12, rel=2e-5)
    assert got[1] == pytest.approx(1.3416432405921524e-6, rel=1e-10)


def test_the_later_units_against_an_exact_renewal_sum():
    # An exponential life and a repair of a fixed 5 hours: the n-th failure
    # is by t when n lives fit in t - 5 (n - 1), a gamma CDF, so the
    # expected failures are the sum of those (no curve's closed form: a
    # fixed repair goes through the grid, with the bound in force).
    lam, fixed = 1e-3, 5.0
    part = NonRepairable(
        E([lam]), time_to_replace=surv.ExactEventTime.from_params([fixed])
    )
    assert unit_events(part, 3000.0).renew_cdf is not None

    def exact(t):
        total, n = 0.0, 1
        while lam * (t - (n - 1) * fixed) > 0.0:
            term = gammainc(n, lam * (t - (n - 1) * fixed))
            total += term
            if term < 1e-18:
                break
            n += 1
        return total

    t = np.array([1e-9, 1e-3, 3.0, 20.0, 500.0, 3000.0])
    got = part.failures(t, 0.0).expected_failures
    want = np.array([exact(x) for x in t])
    # Before the first repair can end no later unit fails: the first's
    # chance alone, 1 - exp(-lam t), to its digits.
    np.testing.assert_allclose(got[:3], -np.expm1(-lam * t[:3]), rtol=1e-14)
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_the_bound_is_not_applied_where_it_does_not_hold():
    life, repair = W([500.0, 1.5]), E([0.5])
    plain = NonRepairable(life, time_to_replace=repair)
    assert unit_events(plain, 1000.0).renew_cdf is not None
    # Replaced at an age within the grid: units are renewed without
    # failing, so more may be put in service than failures allow.
    aged = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": {
                "reliability": life,
                "repairability": repair,
                "preventive": {"interval": 200.0},
            }
        },
    )
    states = _curves._states(aged, None, set())
    curves = _curves._availability_curves(
        aged, 1000.0, set(), counts=True, state=states
    )
    assert curves["u"].unit_events.renew_cdf is None
    # Down at 0: its first failure's chance is 0, but later units fail.
    down = {"u": NodeState(alive=False, down_for=0.2)}
    assert unit_events(plain, 1000.0, down).renew_cdf is None
    # Upgraded with the unit in service kept: the units put in service
    # from the upgrade on have another life, within one curve.
    upgraded = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": {
                "reliability": life,
                "repairability": repair,
                "upgrade": {
                    "at": 300.0,
                    "reliability": W([900.0, 2.0]),
                    "replace_in_service": False,
                },
            }
        },
    )
    states = _curves._states(upgraded, None, set())
    curves = _curves._availability_curves(
        upgraded, 1000.0, set(), counts=True, state=states
    )
    assert curves["u"].unit_events.renew_cdf is None
    # Down at 0, the later units' failures are still counted.
    rbd = RepairableRBD([("s", "u"), ("u", "t")], {"u": plain})
    failures = rbd.expected_events(100.0, state=down).node_failures["u"]
    assert 0.0 < failures < 1.0


def test_no_later_unit_fails_while_the_first_has_not():
    # A life of exactly 50 hours, replaced at once: nothing has failed
    # strictly before 50, though F(50) = 1 (the bound is 0, not inf).
    part = NonRepairable(surv.ExactEventTime.from_params([50.0]))
    got = part.failures(np.array([49.0, 50.0]), 0.0).expected_failures
    assert got[0] == 0.0 and got[1] == 0.0


def test_the_bound_is_over_its_exact_value_after_its_rounding():
    # F1 q / (1 - q) is tight (a unit dead on arrival, replaced at once),
    # so its own arithmetic must not take it under: over many inputs, the
    # bound worked out in floats is at or over it worked out exactly from
    # the same floats (without the margin about half came out under).
    from fractions import Fraction

    from repyability.rbd._point_availability import _later_bound

    generator = np.random.default_rng(7)
    firsts = generator.uniform(0.001, 0.95, 4000)
    renewed = np.where(
        generator.random(4000) < 0.5, firsts, generator.uniform(0, 0.95, 4000)
    )
    repaired = np.where(
        generator.random(4000) < 0.5, 1.0, generator.uniform(0, 1, 4000)
    )
    # And q near 1, where the rounding of q carries whole into 1 - q.
    near = 1.0 - 10.0 ** generator.uniform(-12, -2, (2, 2000))
    firsts = np.concatenate((firsts, near[0]))
    renewed = np.concatenate((renewed, near[0]))
    repaired = np.concatenate((repaired, near[1]))
    bounds = _later_bound(firsts, renewed, repaired)
    for first, f, g, bound in zip(firsts, renewed, repaired, bounds):
        q = Fraction(float(f)) * Fraction(float(g))
        exact = Fraction(float(first)) * q / (1 - q)
        assert Fraction(float(bound)) >= exact
        assert float(bound) <= float(exact) * (1 + 1e-14 / float(1 - q))


def test_a_unit_dead_on_arrival_replaced_at_once_counts_3_7():
    # 30% dead on arrival, replaced at once: 0.3 / 0.7 = 3/7 failed just
    # after 0, the bound exactly, to the rounding.
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {"u": NonRepairable(W([1000.0, 2.0], f0=0.3))},
    )
    failures = rbd.expected_events(1e-6).node_failures["u"]
    assert failures == pytest.approx(3 / 7, rel=1e-15)
