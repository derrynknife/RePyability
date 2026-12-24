"""Replacement on condition in the long run (#145): a component inspected
every interval and replaced, at an inspection, when it is more likely than
a threshold to fail before the next. Its long-run values from its renewal
cycle, checked against block replacement (a threshold of 0 replaces at
every inspection), run to failure (a threshold no age reaches), following a
cycle to its end, and the simulation."""

import numpy as np
import pytest
import surpyval as surv
from scipy import stats
from scipy.optimize import brentq

from repyability import RepairableRBD
from repyability.rbd import _block_replacement
from repyability.rbd import _condition_replacement as condition
from repyability.rbd import _curves, _long_run
from repyability.rbd import routes as r

W, E, LN = (
    surv.Weibull.from_params,
    surv.Exponential.from_params,
    surv.LogNormal.from_params,
)
LIFE, REPAIR = W([100.0, 2.5]), LN([1.0, 0.5])
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def unit(policy="condition", threshold=0.3, duration=None, **costs):
    preventive = {"interval": 30.0, "policy": policy}
    if policy == "condition":
        preventive["threshold"] = threshold
    if duration is not None:
        preventive["duration"] = duration
    for key in ("cost", "inspection_cost"):
        if key in costs:
            preventive[key] = costs.pop(key)
    return {
        "reliability": LIFE,
        "repairability": REPAIR,
        "preventive": preventive,
        **costs,
    }


LONG_RUN = (
    "mean_availability",
    "mean_unavailability",
    "system_failure_frequency",
    "mean_time_between_failures",
    "expected_cost_rate",
)


@pytest.mark.parametrize("duration", [None, E([0.5])])
def test_a_threshold_of_0_replaces_at_every_inspection(duration):
    # Any unit up at an inspection is then more likely than 0 to fail before
    # the next: block replacement.
    costs = dict(cost=30.0, repair_cost=100.0)
    on_condition = RepairableRBD(
        PAIR,
        {
            "a": unit(threshold=0.0, duration=duration, **costs),
            "b": unit(threshold=0.0),
        },
        downtime_cost_rate=50.0,
    )
    block = RepairableRBD(
        PAIR,
        {
            "a": unit("block", duration=duration, **costs),
            "b": unit("block"),
        },
        downtime_cost_rate=50.0,
    )
    for name in LONG_RUN:
        assert getattr(on_condition, name)() == pytest.approx(
            getattr(block, name)(), rel=1e-12
        )
    for a, b in zip(
        on_condition.birnbaum_importance().values(),
        block.birnbaum_importance().values(),
    ):
        assert a == pytest.approx(b, rel=1e-11)


def test_a_threshold_no_inspection_reaches_runs_to_failure():
    # Priced, as the cost analyses refuse a diagram with nothing priced.
    never = RepairableRBD(
        PAIR, {"a": unit(threshold=1.0, repair_cost=100.0), "b": unit()}
    )
    plain = RepairableRBD(
        PAIR,
        {
            "a": {
                "reliability": LIFE,
                "repairability": REPAIR,
                "repair_cost": 100.0,
            },
            "b": unit(),
        },
    )
    for name in LONG_RUN:
        assert getattr(never, name)() == pytest.approx(
            getattr(plain, name)(), rel=1e-6
        )
    cycle = _long_run._block_cycle(never, "a")
    assert cycle.replaced == 0.0


def test_the_rest_of_a_long_cycle_is_summed_as_it_falls(monkeypatch):
    # Rarely replaced: a cycle of some 800 hours and 8 failures, whose tail
    # is summed as a geometric series once an inspection leaves what the one
    # before it left; following it to its end gives the same.
    quick = condition.condition_cycle(LIFE, REPAIR, E([0.5]), 30.0, 0.7)
    monkeypatch.setattr(condition._Carried, "repeats", lambda *args: False)
    slow = condition.condition_cycle(LIFE, REPAIR, E([0.5]), 30.0, 0.7)
    # By the cycle's integral equation, which
    # ``test_a_cycle_by_its_integral_equation`` solves apart from the package
    # (801.28 before, as units were judged at the ages of the grid's points).
    assert quick.length == pytest.approx(801.43856, rel=1e-5)
    for field in ("up", "length", "failures", "before", "after"):
        assert getattr(quick, field) == pytest.approx(
            getattr(slow, field), rel=1e-9
        )
    np.testing.assert_allclose(
        quick.availability, slow.availability, rtol=1e-9
    )


def by_its_integral_equation(life, repair, wait, T, threshold):
    """The mean length and failures of a cycle of a unit inspected every
    ``T`` and replaced at an inspection it is likelier than ``threshold`` to
    fail before the next of, put into service as new an exponential time of
    mean ``wait`` after the inspection (scipy's distributions for the rest).

    A unit put into service at a phase of the inspections is replaced, if it
    lasts, at a set age: the first of its ages at an inspection past the age
    ``limit`` that is so likely to fail. So the means from there to the
    replacement solve an equation over the phases, of the density of a life
    shorter than that age and a repair: by Gauss-Legendre quadrature, over
    phases counted from the one at which that age jumps by ``T``."""
    x, w = np.polynomial.legendre.leggauss(12)

    def over(edges):
        """Points between ``edges`` (its last axis), and their weights."""
        half = 0.5 * np.maximum(np.diff(edges), 0.0)[..., None]
        points = edges[..., :-1, None] + half * (1.0 + x)
        shape = (*edges.shape[:-1], -1)
        return points.reshape(shape), (half * w).reshape(shape)

    def likely(age):
        return 1.0 - life.sf(age + T) / life.sf(age)

    limit = brentq(lambda a: likely(a) - threshold, 0.0, 3.0 * life.mean())
    panels = np.linspace(0.0, T, 13)
    phase, weight = over(panels)
    until = limit + T - phase
    splits = repair.ppf([0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99, 0.999])
    splits = np.r_[0.0, splits, repair.ppf(1 - 1e-6), repair.ppf(1 - 1e-13)]
    chance = np.zeros((len(phase), len(phase)))
    for k in range(int((until.max() + splits[-1]) / T) + 2):
        after = phase - phase[:, None] + k * T
        low = np.maximum(after - until[:, None], 0.0)[..., None]
        ends = np.clip(splits, low, np.maximum(after[..., None], low))
        r, dr = over(ends)
        density = life.pdf(after[..., None] - r) * repair.pdf(r) * dr
        chance += density.sum(axis=-1) * weight
    fails = life.cdf(until)
    np.testing.assert_allclose(chance.sum(axis=1), fails, atol=1e-8)
    s, ds = over(until[:, None] * np.linspace(0.0, 1.0, 30))
    served = np.sum(life.sf(s) * ds, axis=1)
    each = np.c_[served + fails * repair.mean(), fails]
    means = np.linalg.solve(np.eye(len(phase)) - chance, each)
    # From the inspection: the unit goes into service after its wait.
    jump = np.ceil(limit / T) * T - limit
    cuts = np.concatenate([jump + T * np.arange(-1, 9), wait * np.arange(60)])
    u, du = over(np.unique(cuts[cuts >= 0.0]))
    since = np.mod(u - jump, T)
    panel = np.minimum(np.searchsorted(panels, since, side="right") - 1, 11)
    ours = phase.reshape(12, 12)[panel]
    apart = ours[:, None, :] - ours[:, :, None] + np.eye(12)
    ratios = (since[:, None, None] - ours[:, None, :]) / -apart
    ratios[:, np.arange(12), np.arange(12)] = 1.0
    share = np.prod(ratios, axis=2)
    then = np.einsum("ij,ijk->ik", share, means.reshape(12, 12, 2)[panel])
    length, count = (np.exp(-u / wait) / wait * du) @ then
    return wait + length, count


def test_a_cycle_by_its_integral_equation():
    length, failures = by_its_integral_equation(
        stats.weibull_min(2.5, scale=100.0),
        stats.lognorm(0.5, scale=np.e),
        2.0,
        30.0,
        0.7,
    )
    assert length == pytest.approx(801.43856, rel=1e-8)
    cycle = condition.condition_cycle(LIFE, REPAIR, E([0.5]), 30.0, 0.7)
    assert cycle.length == pytest.approx(length, rel=1e-5)
    assert cycle.failures == pytest.approx(failures, rel=1e-5)


def test_the_simulation_agrees():
    threshold = 0.35
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": unit(
                threshold=threshold,
                duration=E([0.5]),
                cost=30.0,
                inspection_cost=2.0,
                repair_cost=100.0,
            )
        },
    )
    # A long window, so that the start from new does not weigh.
    result = rbd.availability(200_000.0, mc_samples=20, seed=7)
    window = result.n_simulations * result.time_simulated_to
    assert result.system_uptime / window == pytest.approx(
        rbd.mean_availability(), abs=6e-4
    )
    assert result.system_failures / window == pytest.approx(
        rbd.system_failure_frequency(), rel=0.03
    )
    cost = result.cost.samples / result.time_simulated_to
    assert cost.mean() == pytest.approx(rbd.expected_cost_rate(), rel=0.015)
    # Each inspection the unit is up at is charged.
    inspections = result.cost.by_category["inspection"]
    cycle = _long_run._block_cycle(rbd, "a")
    assert inspections / result.time_simulated_to == pytest.approx(
        2.0 * cycle.before / 30.0, rel=0.015
    )


def test_the_routes():
    rbd = RepairableRBD(PAIR, {"a": unit(), "b": unit("block")})
    report = rbd.analysis_routes()
    route = report["mean_availability"]
    assert route.route == r.NUMERICAL
    assert "replacement on condition" in route.reason
    assert "a" in route.nodes
    # Over time too (#161): followed from one inspection to the next.
    over = report["point_availability"]
    assert over.route == r.NUMERICAL
    route, reason = _curves._node_over_time(rbd, "a", "availability")
    assert route == r.NUMERICAL and "replacement on condition" in reason
    assert 0.0 < float(np.ravel(rbd.point_availability(10.0))[0]) < 1.0


def test_a_cycle_that_has_settled_is_not_followed_on(monkeypatch):
    """A unit rarely replaced, whose repairs take the time of an interval on
    average and up to 28 times it: a cycle is of some 674 intervals, each as
    the last from the fortieth or so on. (What the rounding of its repairs'
    running total left in the ages of its units hid that, and 8,000 were
    followed.)"""
    life = surv.Gamma.from_params([3.0, 0.00216185657])
    monkeypatch.setattr(_block_replacement, "_MAX_INTERVALS", 100)
    found = condition.condition_cycle(
        life, E([0.00063262]), None, 1590.0, 0.9411664384
    )
    assert found.length / 1590.0 == pytest.approx(673.8, abs=0.1)
    # Each cycle is its lives, one for each unit put in but the one replaced,
    # and their repairs.
    down = found.length - found.up
    assert down == pytest.approx(found.failures / 0.00063262, rel=1e-9)
