"""Lifetimes drawn of nodes made of units with a fixed probability of
failing (surpyval's ``FixedEventProbability``): such a unit has failed at the
start, or never does. surpyval draws whether it fails, 1 or 0, which is no
lifetime, so the nodes' own draws are held to closed forms and to ``sf``."""

import numpy as np
import pytest
from surpyval import FixedEventProbability, Weibull

from repyability.rbd.degrading_node import DegradingNode
from repyability.rbd.non_repairable_rbd import NonRepairableRBD
from repyability.rbd.repeated_node import RepeatedNode
from repyability.rbd.repeated_standby_node import RepeatedStandbyNode
from repyability.rbd.standby_node import StandbyModel
from repyability.tests.catalogue import mixture_life

P, W = FixedEventProbability.from_params(0.3), Weibull.from_params([50, 2])
SPARE = FixedEventProbability.from_params(0.2)
DRAWS = 40_000

NODES = {
    "parallel": lambda: RepeatedNode(P, 2, "parallel"),
    "series": lambda: RepeatedNode(P, 3, "series"),
    "repeated standby": lambda: RepeatedStandbyNode(P, 3),
    "repeated standby, switched": lambda: RepeatedStandbyNode(
        P, 3, switching_probability=0.8
    ),
    "cold": lambda: StandbyModel([P, W, SPARE]),
    "cold, switched": lambda: StandbyModel(
        [P, W, SPARE], switching_probability=0.8
    ),
    "cold, that may not start": lambda: StandbyModel(
        [P, W, SPARE], start_probability=0.8
    ),
    "cold, two needed": lambda: StandbyModel([P, W, W], k=2),
    "cold, two needed, switched": lambda: StandbyModel(
        [P, W, W], k=2, switching_probability=0.8
    ),
    "warm": lambda: StandbyModel([W, P, W], dormancy_factor=0.5),
    "hot, two needed": lambda: StandbyModel(
        [W, P, W, SPARE], k=2, dormancy_factor=1.0
    ),
    "stages": lambda: DegradingNode([(2.0, W), (1.0, P)]),
}


def held_to(draws, sf):
    """The shares of the draws beyond some times, 0 and all but for ever
    among them, are ``sf`` there, within 5 standard errors."""
    t = np.array([0.0, 20.0, 50.0, 90.0, 1e6])
    right = np.asarray(sf(t), dtype=float)
    seen = np.mean(np.asarray(draws)[:, None] > t, axis=0)
    error = np.sqrt(np.maximum(right * (1.0 - right), 1e-6) / len(draws))
    assert np.all(np.abs(seen - right) < 5.0 * error), (seen, right)


@pytest.mark.parametrize("kind", list(NODES))
def test_a_node_s_own_draws_are_its_reliability_s(kind):
    node = NODES[kind]()
    held_to(node.random(DRAWS, seed=1), node.sf)
    # And so are a diagram's with it.
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": node})
    held_to(rbd.random(DRAWS, seed=2), rbd.sf)


def test_by_hand():
    pair = RepeatedNode(P, 2, "parallel").random(DRAWS, seed=3)
    assert set(np.unique(pair)) == {0.0, np.inf}
    assert np.mean(pair == 0.0) == pytest.approx(0.09, abs=0.007)
    # One that never fails is as good for ever, and one that has failed
    # leaves the spare's life alone.
    group = StandbyModel([P, W]).random(DRAWS, seed=4)
    lasting = np.isinf(group)
    assert np.mean(lasting) == pytest.approx(0.7, abs=0.012)
    assert np.mean(group[~lasting]) == pytest.approx(W.mean(), rel=0.03)


def test_in_a_diagram_drawn_one_event_after_another():
    # (A mixture's draws cannot be replayed, so no node's are in a block.)
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")],
        {"a": StandbyModel([P, W]), "b": mixture_life(), "c": SPARE},
    )
    held_to(rbd.random(4_000, seed=5), rbd.sf)
