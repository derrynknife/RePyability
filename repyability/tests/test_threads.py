"""Simulations called from several threads at once (#216).

A diagram kept in memory and simulated from several threads (as a tool or
an API server does) gives each call what it gives alone: the same for the
same seed, and no error. The event loop keeps a run's state on the diagram,
and draws that cannot be streamed come from numpy's global RNG, so the runs
take turns (``repyability.utils.wrappers.SIMULATIONS``).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd.results import plain
from repyability.tests.catalogue import (
    campaign_kinds,
    nonrepairable_kinds,
    repairable_kinds,
)
from repyability.tests.test_simulation_engines import identical


def together(job, n: int = 6, threads: int = 4, rounds: int = 2) -> None:
    """Each of ``n`` seeded calls of ``job``, run alone and then all at
    once on ``threads`` threads, gives the same."""
    alone = [job(i) for i in range(n)]
    for _ in range(rounds):
        with ThreadPoolExecutor(threads) as pool:
            for i, result in enumerate(pool.map(job, range(n))):
                identical(result, alone[i])


def test_the_issue_s_diagram():
    unit = {
        "reliability": surv.Weibull.from_params([500, 2.0]),
        "repairability": surv.LogNormal.from_params([2.5, 0.5]),
    }
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
    )
    together(
        lambda i: rbd.availability(
            t_simulation=1000.0,
            mc_samples=100,
            seed=i,
            control_variate=False,
            engine="python",
        ).uptimes
    )


@pytest.mark.parametrize(
    "name",
    [
        "unstreamable",
        "unstreamable maintenance",
        "nested_maintained",
        "one repair crew",
        "standby group",
        "common cause, tested",
    ],
)
def test_availability_and_cost_from_threads(name):
    rbd = repairable_kinds()[name]
    options = dict(t_simulation=300.0, mc_samples=40, control_variate=False)

    def job(i):
        out = {"availability": rbd.availability(seed=i, **options)}
        if rbd.has_costs:
            out["cost"] = rbd.cost(seed=i, **options)
        return out

    together(job)


@pytest.mark.parametrize("name", sorted(campaign_kinds()))
def test_campaigns_from_threads(name):
    # One campaign simulated from several threads: each seeded call
    # draws from its own generator and keeps nothing on the campaign.
    campaign = campaign_kinds()[name]
    options = {"method": "simulate", "mc_samples": 400}

    def job(i):
        done = campaign.completion(seed=i, **options)
        found = campaign.failures(seed=i, **options)
        at = campaign.states(seed=i, **options)
        return {
            "through": done.every_through,
            "leg": done.every_leg,
            "issued": dict(found.issued),
            "demands": dict(found.demands),
            "stock": dict(at.stock),
        }

    together(job)


def test_different_diagrams_at_once():
    # Their draws that cannot be streamed share numpy's global RNG.
    first = repairable_kinds()["unstreamable"]
    second = repairable_kinds()["unstreamable maintenance"]

    def job(i):
        rbd = first if i % 2 else second
        return rbd.availability(
            300.0, mc_samples=40, seed=i, control_variate=False
        ).uptimes

    together(job)


def test_timelines_from_threads():
    rbd = repairable_kinds()["maintained"]
    together(lambda i: rbd.simulate_timelines(200.0, mc_samples=20, seed=i))


@pytest.mark.parametrize("name", ["plain", "unreplayable", "nested"])
def test_lifetimes_from_threads(name):
    rbd = nonrepairable_kinds()[name]
    together(lambda i: rbd.random(500, seed=i))


def test_the_global_rng_is_left_as_it_was():
    rbd = repairable_kinds()["unstreamable"]
    np.random.seed(3)
    expected = np.random.random(4)
    np.random.seed(3)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda i: rbd.availability(
                    300.0, mc_samples=20, seed=i, control_variate=False
                ),
                range(6),
            )
        )
    np.testing.assert_array_equal(np.random.random(4), expected)


def test_shards_on_threads():
    # A run's shards each take their turn where they run: on threads, they
    # must not wait for the run that sent them.
    rbd = repairable_kinds()["nested_maintained"]
    options = dict(mc_samples=40, seed=4, control_variate=False)
    alone = rbd.availability(300.0, **options)
    with ThreadPoolExecutor(3) as pool:
        sharded = rbd.availability(
            300.0, shard_map=pool.map, shard_size=10, **options
        )
    np.testing.assert_array_equal(sharded.uptimes, alone.uptimes)


def test_lever_analyses_from_threads():
    # An analysis that rebuilds the diagram keeps its curves on it while
    # it runs (``RepairableRBD._keeping_curves``) and hands them to each
    # diagram it rebuilds: from several threads on one diagram, each
    # call gives what it gives alone, and no error (the exact methods
    # do not take turns).
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {
            node: {
                "reliability": surv.Weibull.from_params(
                    [100.0 + 20.0 * i, 1.6]
                ),
                "repairability": surv.LogNormal.from_params(
                    [0.5 + 0.1 * i, 0.6]
                ),
            }
            for i, node in enumerate("abc")
        },
    )

    def job(i):
        x = 20.0 + 10.0 * (i % 3)
        if i % 2:
            return plain(rbd.tornado(x=x))
        return plain(rbd.parameter_sensitivity(x=x))

    alone = [job(i) for i in range(8)]
    for _ in range(3):
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(job, range(8))) == alone


def test_uncertainty_from_threads():
    # Seeded draws of fitted models' parameters, and the delta method,
    # from several threads on one diagram give what they give alone.
    from repyability import NonRepairableRBD

    rng = np.random.default_rng(2)
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": surv.Weibull.fit(1000.0 * rng.weibull(1.5, 40)),
            "b": surv.Exponential.fit(800.0 * rng.exponential(size=30)),
        },
    )

    def job(i):
        if i % 2:
            return plain(rbd.uncertainty_importance(400.0, method="delta"))
        return rbd.sf_uncertainty(400.0, n_draws=50, seed=i).samples

    together(job)


def test_a_call_gathers_only_its_own_threads_fits():
    # A call under way on one thread gathers the offset fits with no
    # finite maximum that its own draws take, for its one warning; a fit
    # drawn on another thread meanwhile, outside any call, is warned of
    # there and then, not gathered into the first thread's call.
    import threading
    import warnings

    from repyability.rbd import uncertainty

    class NoMaximum:
        maximum = uncertainty.NO_FINITE_MAXIMUM

    inside, outside = threading.Event(), threading.Event()
    found = []

    def call():
        def run():
            inside.set()
            outside.wait(10.0)
            found.extend(uncertainty._NO_ESTIMATE.get() or [])

        uncertainty.gathered(run)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thread = threading.Thread(target=call)
        thread.start()
        assert inside.wait(10.0)
        uncertainty._warn_no_estimate(NoMaximum(), "elsewhere")
        outside.set()
        thread.join(10.0)
    assert found == []
    said = [str(w.message) for w in caught]
    assert len(said) == 1 and said[0].startswith("elsewhere: ")
