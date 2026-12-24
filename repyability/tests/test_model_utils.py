"""Tests for the model-capability helpers, which also double as a surpyval
compatibility guard: they pin the distribution-name assumptions the RBD code
relies on, so an upstream surpyval rename fails here loudly rather than
silently changing reliability results.
"""

import numpy as np
import pytest
import surpyval as surv
from surpyval import FixedEventProbability

from repyability import NonRepairable, RepairableRBD
from repyability.maintenance import run_to_failure
from repyability.rbd._model_utils import (
    distribution_name,
    is_exponential,
    is_fixed_probability,
    model_mean,
    never_fails,
)
from repyability.rbd._point_availability import knots
from repyability.rbd.helper_classes import PerfectReliability
from repyability.rbd.standby_node import StandbyModel


def test_distribution_name_of_parametric():
    assert distribution_name(surv.Weibull.from_params([100, 2])) == "Weibull"
    assert (
        distribution_name(surv.Exponential.from_params([0.01]))
        == "Exponential"
    )
    assert (
        distribution_name(FixedEventProbability.from_params(0.1))
        == "FixedEventProbability"
    )


def test_distribution_name_none_for_non_distribution_models():
    # Models without a surpyval ``.dist`` return None rather than raising.
    assert distribution_name(PerfectReliability) is None
    standby = StandbyModel(
        [
            surv.Weibull.from_params([5, 1.1]),
            surv.Weibull.from_params([5, 1.1]),
        ]
    )
    assert distribution_name(standby) is None
    assert distribution_name(object()) is None


def test_is_fixed_probability():
    assert is_fixed_probability(FixedEventProbability.from_params(0.2))
    assert not is_fixed_probability(surv.Weibull.from_params([100, 2]))
    assert not is_fixed_probability(PerfectReliability)


def test_a_probability_of_failing_has_no_mean_of_its_own():
    # surpyval's mean of a probability of failing is the probability: a unit
    # that fails at once with a chance of 0.1, or never, does not last 0.1 on
    # average, and nine in ten never fail.
    model = FixedEventProbability.from_params(0.1)
    assert never_fails(model) == pytest.approx(0.9, abs=1e-15)
    assert model_mean(model) == np.inf
    assert never_fails(FixedEventProbability.from_params(1.0)) == 0.0
    assert model_mean(FixedEventProbability.from_params(1.0)) == 0.0


@pytest.mark.parametrize(
    "life",
    [
        FixedEventProbability.from_params(0.1),
        surv.Weibull.from_params([100.0, 1.0], lfp_p=0.1),
    ],
    ids=["a probability", "a share that fails in time"],
)
def test_units_that_never_fail_end_up_for_good(life):
    # Sooner or later each has a unit that never fails: always up, no
    # failures, no cost and no stock in the long run.
    part = NonRepairable(life, surv.Exponential.from_params([0.5]))
    part.set_costs_planned_and_unplanned(1.0, 5.0)
    assert part.mean_availability() == 1.0
    assert part.mean_unavailability() == 0.0
    assert part.failure_frequency() == 0.0
    plan = run_to_failure(part)
    assert (plan.mean_life, plan.cost_rate) == (np.inf, 0.0)
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": life,
                "repairability": surv.Exponential.from_params([0.5]),
            }
        },
    )
    with pytest.raises(NotImplementedError, match="its demand has no long"):
        rbd.spares_stock(50.0, fill_rate=0.9)
    # Over a hundred mean lives of those that fail, k are used with a chance
    # of 0.1^k 0.9.
    used = rbd.spares_demand(10_000.0)["a"].probabilities[:4]
    assert used == pytest.approx([0.9, 0.09, 0.009, 0.0009], rel=1e-6, abs=0)


def test_is_exponential():
    assert is_exponential(surv.Exponential.from_params([0.01]))
    assert not is_exponential(surv.Weibull.from_params([100, 2]))
    assert not is_exponential(PerfectReliability)


def test_a_fault_in_a_model_probe_is_raised_not_swallowed():
    # A model that cannot take the quantiles asked gives no knots; a fault
    # (here a NameError, as a bug would raise) is not taken for that.
    class CannotTake:
        def qf(self, p):
            raise ValueError("p out of range")

    class Faulty:
        def qf(self, p):
            raise NameError("name 'q' is not defined")

    assert knots(CannotTake()).size == 0
    with pytest.raises(NameError):
        knots(Faulty())
    assert np.all(knots(surv.Weibull.from_params([10.0, 2.0])) > 0)
