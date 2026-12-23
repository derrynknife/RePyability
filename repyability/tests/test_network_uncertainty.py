"""How sure a repaired network's availability is (UC-200): the draws are a
diagram's, and each draw's value is the closed form of the network with the
models drawn."""

import itertools
import warnings

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv

from repyability import Network
from repyability.rbd.routes import Refused

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LN = surv.LogNormal.from_params

BRIDGE = {
    "a": ("s", "x"),
    "b": ("s", "y"),
    "c": ("x", "y"),
    "d": ("x", "t"),
    "e": ("y", "t"),
}
PATHS = [{"a", "d"}, {"b", "e"}, {"a", "c", "e"}, {"b", "c", "d"}]
TIMES = np.array([0.0, 2.0, 30.0, 400.0])


def spec(life, repair, **more):
    return {"reliability": life, "repairability": repair, **more}


def joined(q):
    """The chance that the bridge's terminals are joined, with its links
    down with the chances ``q``: every state counted."""
    total = 0.0
    for state in itertools.product([True, False], repeat=5):
        up = {n for n, works in zip(BRIDGE, state) if works}
        if any(path <= up for path in PATHS):
            total = total + np.prod(
                [1 - q[n] if n in up else q[n] for n in BRIDGE], axis=0
            )
    return total


def down(rate, mend, t):
    return rate / (rate + mend) * -np.expm1(-(rate + mend) * t)


def spent_down(rate, mend, t):
    """The average over ``[0, t]`` of ``down``."""
    both = rate + mend
    return rate / both * (1 + np.expm1(-both * t) / (both * t))


RATES = dict(a=0.01, b=0.02, c=0.03, d=0.015, e=0.025)


def bridge(**changed):
    models = {n: spec(E([RATES[n]]), E([0.4])) for n in BRIDGE}
    models.update(changed)
    return Network({n: (*BRIDGE[n], models[n]) for n in BRIDGE}, "s", "t")


def matched(samples, right):
    """Each row of ``samples`` beside the row of ``right`` it is nearest
    to, every one of which some draw must have given."""
    right = np.asarray(right)
    nearest = np.abs(samples[:, None] - right[None]).max(axis=2).argmin(1)
    assert set(nearest) == set(range(len(right)))
    np.testing.assert_allclose(samples, right[nearest], rtol=1e-13)


def test_each_draw_is_every_state_counted_with_its_models():
    # Link a may fail at any of three rates, and link e be repaired at
    # either of two: six networks.
    rates, mends = (0.004, 0.01, 0.05), (0.1, 0.9)
    given = {
        "a": [E([r]) for r in rates],
        "e": {"repairability": [E([m]) for m in mends]},
    }
    right = {"point": [], "long": []}
    for rate, mend in itertools.product(rates, mends):
        moved = {n: (r, 0.4) for n, r in RATES.items()}
        moved["a"], moved["e"] = (rate, 0.4), (RATES["e"], mend)
        for key, t in ("point", TIMES), ("long", np.array([1e9])):
            q = {n: down(*pair, t) for n, pair in moved.items()}
            right[key].append(joined(q))
    net = bridge()
    point = net.point_availability_uncertainty(
        TIMES, given, n_draws=60, seed=3
    )
    matched(point.samples, right["point"])
    np.testing.assert_array_equal(point.nominal, net.point_availability(TIMES))
    assert point.band == "given"
    long = net.mean_availability_uncertainty(given, n_draws=60, seed=3)
    matched(long.samples[:, None], right["long"])
    assert long.nominal == net.mean_availability()


def test_a_mission_s_draws_are_the_closed_form():
    # Two links one after the other, down with q each: q1 + q2 - q1 q2,
    # averaged over the mission; the product's integral by quadrature.
    net = Network(
        {
            "a": ("s", "m", spec(E([0.01]), E([0.4]))),
            "p": ("m", "t", 0.02),
        },
        "s",
        "t",
    )
    rates = (0.002, 0.03)
    found = net.mission_availability_uncertainty(
        TIMES[1:], {"a": [E([r]) for r in rates]}, n_draws=20, seed=1
    )
    right = [0.98 * (1 - spent_down(r, 0.4, TIMES[1:])) for r in rates]
    matched(found.samples, right)


def drawable():
    """A one-way bridge of every kind of model a diagram draws."""
    rng = np.random.default_rng(5)
    life = surv.Weibull.fit(80 * rng.weibull(1.5, 40))
    repair = surv.LogNormal.fit(np.exp(rng.normal(0.5, 0.6, 30)))
    models = {
        "a": spec(life, repair),
        "b": spec(life, repair),
        "c": spec(E([0.03]), surv.Weibull.fit(3 * rng.weibull(2, 20))),
        "d": spec(W([120.0, 0.8]), W([4.0, 2.0])),
        "e": spec(
            surv.CrowAMSAA.fit(np.cumsum(rng.exponential(60, 30))), E([0.5])
        ),
    }
    return Network(
        {n: (*BRIDGE[n], models[n]) for n in BRIDGE},
        "s",
        "t",
        nodes={
            "x": spec(
                E([0.002]),
                E([0.5]),
                inspection={"interval": 40.0, "duration": LN([-1.0, 0.4])},
            )
        },
        directed=True,
    )


@pytest.mark.parametrize("sampling", ["random", "sobol"])
def test_the_draws_are_the_drawn_diagram_s(sampling):
    # By default every fit, a's and b's life and repair drawn once for
    # both, a fitted process as itself; or as given, by role.
    net = drawable()
    rbd = net.to_rbd()
    tested = {
        ("a", "b"): "fit",
        "x": {"inspection.duration": {"sigma": st.uniform(0.2, 0.4)}},
        "e": {"reliability": "fit", "repairability": [E([0.2]), E([0.8])]},
    }
    for given in (None, tested):
        for method in ("point", "mission"):
            ours, theirs = (
                getattr(which, f"{method}_availability_uncertainty")(
                    TIMES[1:], given, n_draws=8, seed=2, sampling=sampling
                )
                for which in (net, rbd)
            )
            # The diagram's availabilities are of its curves of being up,
            # whose grids are within 4e-6 of the network's, one less the
            # chance of being down.
            np.testing.assert_allclose(
                ours.samples, theirs.samples, rtol=0, atol=4e-6
            )
            assert np.ptp(ours.samples, axis=0).max() > 1e-3
            assert ours.band == theirs.band


def test_the_long_run_s_draws_are_the_drawn_diagram_s():
    net = drawable()
    net = Network(
        {n: (*BRIDGE[n], net.models[n]) for n in "abd"}
        | {"e": (*BRIDGE["e"], net.models["c"])},
        "s",
        "t",
        directed=True,
    )
    ours, theirs = (
        which.mean_availability_uncertainty(n_draws=40, seed=2)
        for which in (net, net.to_rbd())
    )
    np.testing.assert_allclose(ours.samples, theirs.samples, rtol=1e-12)


def test_elements_that_are_not_repaired_are_drawn_too():
    # A repaired line, beside one of an uncertain chance of failing in
    # series with one of an uncertain life that is not repaired.
    net = Network(
        {
            "line": ("s", "t", spec(E([0.01]), E([0.4]))),
            "tie": ("s", "m", 0.1),
            "worn": ("m", "t", W([90.0, 2.0])),
        },
        "s",
        "t",
    )
    chances, scales = (0.05, 0.3), (50.0, 200.0)
    given = {
        "tie": [
            surv.FixedEventProbability.from_params(chance)
            for chance in chances
        ],
        "worn": [
            W([scale, 2.0], f0=0.1, lfp_p=0.7, gamma=5.0) for scale in scales
        ],
    }
    t = TIMES
    right = []
    for chance, scale in itertools.product(chances, scales):
        failed = 0.1 + 0.6 * -np.expm1(
            -((np.maximum(t - 5.0, 0.0) / scale) ** 2)
        )
        other = 1 - (1 - chance) * (1 - failed)
        right.append(1 - down(0.01, 0.4, t) * other)
    found = net.point_availability_uncertainty(t, given, n_draws=40, seed=1)
    matched(found.samples, right)
    with pytest.raises(NotImplementedError, match="no long run"):
        net.mean_availability_uncertainty(given)
    route = net.analysis_routes()["mean_availability_uncertainty"]
    assert route.route == "refused" and "no long run" in route.reason
    spread = net.point_availability_uncertainty(
        2.0, {"tie": {"p": st.uniform(0, 0.2)}}, n_draws=200, seed=1
    )
    worn = -np.expm1(-((2 / 90) ** 2))
    q = down(0.01, 0.4, 2.0)
    lowest, highest = (1 - q * (1 - (1 - p) * (1 - worn)) for p in (0.2, 0))
    assert lowest <= spread.samples.min() < spread.samples.max() <= highest


def test_the_shape_is_the_times():
    net, given = bridge(), {"a": {"failure_rate": st.uniform(0.005, 0.01)}}
    one = net.point_availability_uncertainty(9.0, given, n_draws=5, seed=1)
    assert one.samples.shape == (5,) and isinstance(one.nominal, float)
    many = net.point_availability_uncertainty(
        [[9.0, 1.0], [2.0, 3.0]], given, n_draws=5, seed=1
    )
    assert many.samples.shape == (5, 2, 2) and many.nominal.shape == (2, 2)
    np.testing.assert_allclose(many.samples[:, 0, 0], one.samples, rtol=1e-14)
    # A draw leaves the network as it was.
    assert net.point_availability(9.0) == one.nominal


def test_the_decision_diagram_is_built_once(monkeypatch):
    from repyability import network

    net, built = bridge(), []
    plan = network._frontier_plan
    monkeypatch.setattr(
        network, "_frontier_plan", lambda *a: built.append(1) or plan(*a)
    )
    net.mean_availability_uncertainty(
        {"a": {"failure_rate": st.uniform(0.005, 0.01)}}, n_draws=20
    )
    assert len(built) == 1


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_the_draws_do_not_depend_on_the_unit_of_time(scale):
    def found(k):
        line = spec(W([80.0 * k, 1.5]), LN([1.0 + np.log(k), 0.5]))
        net = Network({"a": ("s", "t", line), "b": ("s", "t", 0.1)}, "s", "t")
        return net.mission_availability_uncertainty(
            60.0 * k, {"a": {"beta": st.uniform(1, 1)}}, n_draws=4, seed=1
        ).samples

    np.testing.assert_allclose(found(scale), found(1.0), rtol=1e-8)


def test_what_is_refused():
    net = bridge()
    with pytest.raises(Refused, match="uncertainty="):
        net.mean_availability_uncertainty()
    with pytest.raises(ValueError, match="'z' in uncertainty"):
        net.mean_availability_uncertainty({"z": "fit"})
    with pytest.raises(ValueError, match="no inspection.duration"):
        net.mean_availability_uncertainty(
            {"a": {"inspection.duration": "fit"}}
        )
    with pytest.raises(ValueError, match="0 or more"):
        net.point_availability_uncertainty(-1.0, {"a": [E([1.0])]})
    lives = Network({"a": ("s", "t", W([100.0, 2.0]))}, "s", "t")
    for call in (
        lambda: lives.mean_availability_uncertainty({"a": [E([1.0])]}),
        lambda: lives.point_availability_uncertainty(1.0),
        lambda: lives.mission_availability_uncertainty(1.0),
    ):
        with pytest.raises(Refused, match="sf_uncertainty and mean_unc"):
            call()
    with pytest.raises(
        NotImplementedError, match="point_availability_uncertainty"
    ):
        net.sf_uncertainty(1.0, {"a": [E([1.0])]})


def test_a_model_two_links_share_drawn_for_one_warns():
    line = spec(E([0.01]), E([0.4]))
    net = Network({n: ("s", "t", line) for n in "ab"}, "s", "t")
    rate = {"failure_rate": st.uniform(0.005, 0.01)}
    with pytest.warns(UserWarning, match="drawn without 'b'"):
        net.mean_availability_uncertainty({"a": rate}, n_draws=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net.mean_availability_uncertainty({("a", "b"): rate}, n_draws=2)
