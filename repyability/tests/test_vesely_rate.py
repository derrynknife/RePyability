"""How often a system fails while it is up (``vesely_rate``, the conditional
failure intensity): against the table that the first fault tree code to give
it printed, closed forms, a chain of states followed exactly, and the failure
frequency and the availability it is made of."""

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    FaultTree,
    Network,
    NodeState,
    PerfectReliability,
    RepairableRBD,
)
from repyability.rbd import routes
from repyability.tests.accuracy.chain import Chain

E = surv.Exponential.from_params
W = surv.Weibull.from_params
PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def one(life, repair, **more):
    """A diagram of one component."""
    spec = {"reliability": life, "repairability": repair, **more}
    return RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})


def in_parallel(a, b):
    """Two parts, the system down with both down: a diagram, a fault tree
    and a network."""
    return (
        RepairableRBD(PARALLEL, {"a": a, "b": b}),
        FaultTree({"top": ("and", ["a", "b"])}, {"a": a, "b": b}),
        Network({"a": ("s", "t", a), "b": ("s", "t", b)}, "s", "t"),
    )


def test_the_sample_problem_of_kitt():
    # W. E. Vesely and R. E. Narum, PREP and KITT: Computer Codes for the
    # Automatic Evaluation of a Fault Tree, IN-1349, Idaho Nuclear
    # Corporation, 1970, page F26 ("System information, best brackets"): two
    # of three parts of failure rate 3.5e-5 an hour, or two of three of
    # 2.6e-6, each repaired in 100 hours exactly. Its columns Q, W and L at
    # the multiples of the repair time, and once settled (between them the
    # code interpolated, and is up to 0.1% off).
    hours = np.array([100.0, 200.0, 300.0, 320.0, 340.0, 360.0, 380.0])
    settled = [3.6611891e-5, 7.3138875e-7, 7.3141553e-7]
    printed = np.transpose(
        [
            [3.6739041e-5, 7.3265025e-7, 7.3267716e-7],
            [3.6611743e-5, 7.3138729e-7, 7.3141407e-7],
            *[settled] * 5,
        ]
    )

    def part(rate):
        repair = surv.ExactEventTime.from_params(100.0)
        return {"reliability": E([rate]), "repairability": repair}

    parts = {p: part(3.5e-5) for p in "abc"}
    parts.update({p: part(2.6e-6) for p in "def"})
    tree = FaultTree(
        {
            "top": ("or", ["first", "second"]),
            "first": ("vote", 2, ["a", "b", "c"]),
            "second": ("vote", 2, ["d", "e", "f"]),
        },
        parts,
    )
    given = [
        tree.point_unavailability(hours),
        tree.failure_frequency(hours),
        tree.vesely_rate(hours),
    ]
    np.testing.assert_allclose(given, printed, rtol=3e-8)
    long_run = [
        tree.mean_unavailability(),
        tree.system_failure_frequency(),
        tree.vesely_rate(),
    ]
    np.testing.assert_allclose(long_run, settled, rtol=3e-8)
    # Drawn as a diagram: two of three of the first set, then two of three
    # of the second.
    diagram = RepairableRBD(
        [("s", p) for p in "abc"]
        + [(p, "vote") for p in "abc"]
        + [("vote", p) for p in "def"]
        + [(p, "t") for p in "def"],
        {**parts, "vote": PerfectReliability},
        k={"vote": 2, "t": 2},
    )
    given = diagram.vesely_rate(x=hours)
    np.testing.assert_allclose(given, printed[2], rtol=3e-8)
    assert diagram.vesely_rate() == pytest.approx(settled[2], rel=3e-8)


@pytest.mark.parametrize(
    "repair, more",
    [
        (E([0.1]), {}),
        (surv.LogNormal.from_params([2.0, 0.8]), {}),
        (surv.ExactEventTime.from_params(50.0), {}),
        ("instant", {"inspection": {"interval": 100.0}}),
    ],
)
def test_a_part_of_constant_rate_fails_at_it_whenever_it_is_up(repair, more):
    # However it is repaired, or its failures found.
    part = one(E([1e-3]), repair, **more)
    x = [0.0, 1e-6, 30.0, 170.0, 5000.0]
    np.testing.assert_allclose(part.vesely_rate(x=x), 1e-3, rtol=5e-6)
    assert part.vesely_rate() == pytest.approx(1e-3, rel=1e-9)


def test_two_alike_in_parallel():
    # q(t), each part's probability of being down, in closed form: the pair
    # fails when one does with the other down, 2 q λ (1 - q), of the time
    # they are not both down, 1 - q².
    lam, mu = 1e-3, 0.1
    spec = {"reliability": E([lam]), "repairability": E([mu])}
    x = np.array([[0.0, 1e-9, 1e-3], [1.0, 40.0, 1e5]])
    q = -lam / (lam + mu) * np.expm1(-(lam + mu) * x)
    right = 2 * q * lam / (1 + q)
    for system in in_parallel(spec, spec):
        given = system.vesely_rate(x)
        np.testing.assert_allclose(given, right, rtol=1e-12)
        assert given.shape == (2, 3)
        at = system.vesely_rate(40.0)
        assert type(at) is float and at == given[1, 1]
        # For good: 2 λ² / (μ + 2 λ).
        for settled in (system.vesely_rate(), system.vesely_rate(1e9)):
            assert type(settled) is float
            assert settled == pytest.approx(
                2 * lam**2 / (mu + 2 * lam), rel=1e-12
            )
    diagram = in_parallel(spec, spec)[0]
    assert diagram.vesely_rate() * diagram.mean_up_time() == pytest.approx(1)
    # One held working and it never fails; one held failed and the other is
    # alone; both, and it is never up.
    assert diagram.vesely_rate(["a"]) == 0.0
    assert diagram.vesely_rate(["a"], x=40.0) == 0.0
    held = {"broken_nodes": ["a"]}
    assert diagram.vesely_rate(**held) == pytest.approx(lam, rel=1e-12)
    assert diagram.vesely_rate(x=40.0, **held) == pytest.approx(lam, rel=1e-12)
    held = {"broken_nodes": ["a", "b"]}
    assert np.isnan(diagram.vesely_rate(**held))
    assert np.isnan(diagram.vesely_rate(x=[0.0, 40.0], **held)).all()


def test_not_repaired_it_is_the_hazard_rate():
    # Two lives in parallel that are not repaired, and a repaired part in
    # series: the pair's hazard rate, and the part's own rate.
    life, rate = W([1000.0, 2.0]), 1e-4
    x = np.array([1.0, 300.0, 2000.0])
    f = life.ff(x)
    hazard = 2 * f * life.df(x) / (1 - f**2)
    pump = {"reliability": E([rate]), "repairability": E([0.1])}
    tree = FaultTree(
        {"top": ("or", ["pair", "c"]), "pair": ("and", ["a", "b"])},
        {"a": life, "b": life, "c": pump},
    )
    np.testing.assert_allclose(tree.vesely_rate(x), hazard + rate, rtol=1e-10)
    net = Network(
        {"a": ("s", "m", life), "b": ("s", "m", life), "c": ("m", "t", pump)},
        "s",
        "t",
    )
    np.testing.assert_allclose(net.vesely_rate(x), hazard + rate, rtol=1e-10)
    # Such a system has no long run.
    for system in (tree, net):
        with pytest.raises(NotImplementedError, match="no long run"):
            system.vesely_rate()


def test_a_pair_that_wears_against_its_chain():
    # Each part's life three stages in turn, its repair two: every state of
    # the pair followed exactly. (``u0`` to ``u2`` up, ``d0`` and ``d1``
    # down.)
    leaves = {"u0": 0.03, "u1": 0.03, "u2": 0.03, "d0": 0.5, "d1": 0.5}
    after = {"u0": "u1", "u1": "u2", "u2": "d0", "d0": "d1", "d1": "u0"}

    def moves(state):
        for i, part in enumerate(state):
            to = list(state)
            to[i] = after[part]
            yield leaves[part], tuple(to), {}

    def up(state):
        return any(part[0] == "u" for part in state)

    def fails(state):  # one down, the other in its last stage
        down = sum(part[0] == "d" for part in state)
        return 0.03 * (down == 1 and "u2" in state)

    hours = np.array([2, 20, 90, 4000])
    followed = Chain({("u0", "u0"): 1.0}, moves).follow(hours)
    right = followed.probability(fails) / followed.probability(up)
    part = {
        "reliability": surv.Gamma.from_params([3, 0.03]),
        "repairability": surv.Gamma.from_params([2, 0.5]),
    }
    for system in in_parallel(part, part):
        np.testing.assert_allclose(system.vesely_rate(hours), right, rtol=1e-6)
        assert system.vesely_rate() == pytest.approx(right[-1], rel=1e-6)


def test_replaced_at_an_age_with_an_outage():
    # In the long run its failures over its time up, a cycle at a time:
    # F(T) over the integral of R to T, though its replacements end its
    # periods up too (so not one over the mean of those).
    life = W([1000.0, 2.0])
    part = one(
        life, E([0.1]), preventive={"interval": 800.0, "duration": E([0.5])}
    )
    ages = (np.arange(200_000) + 0.5) * 800.0 / 200_000
    up = 800.0 * np.mean(life.sf(ages))
    assert part.vesely_rate() == pytest.approx(life.ff(800.0) / up, rel=1e-9)
    assert part.vesely_rate() * part.mean_up_time() < 0.6
    # Early, every unit up is the first, at its hazard rate then.
    assert part.vesely_rate(x=1e-3) == pytest.approx(life.hf(1e-3), rel=1e-9)


def test_from_a_state():
    # Up at 0 with 700 hours on it, it is at its hazard rate of that age;
    # down at 0, there is none up to fail until the repair is over.
    life = W([1000.0, 3.0])
    part = one(life, surv.ExactEventTime.from_params(50.0))
    aged = {"a": NodeState(age=700.0)}
    assert part.vesely_rate(x=0.0, state=aged) == pytest.approx(
        life.hf(700.0), rel=1e-12
    )
    down = {"a": NodeState(alive=False, down_for=20.0)}
    given = part.vesely_rate(x=[0.0, 29.0, 31.0], state=down)
    assert np.isnan(given[:2]).all()
    assert given[2] == pytest.approx(life.hf(1.0), rel=1e-6)
    # Settled already, it is the long run's at every time.
    np.testing.assert_allclose(
        part.vesely_rate(x=[0.0, 40.0, 900.0], state="stationary"),
        part.vesely_rate(),
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="for the rate at times: give them"):
        part.vesely_rate(state=aged)


def test_its_times_may_come_first():
    part = one(W([1000.0, 2.0]), E([0.1]))
    assert part.vesely_rate(40.0) == part.vesely_rate(x=40.0)
    np.testing.assert_array_equal(
        part.vesely_rate([1.0, 40.0]), part.vesely_rate(x=[1.0, 40.0])
    )
    with pytest.raises(ValueError, match="negative"):
        part.vesely_rate(-1.0)


@pytest.fixture(scope="module")
def kinds():
    from repyability.tests import catalogue

    return catalogue.repairable_kinds()


def test_once_upgraded_the_long_run_is_the_new_units():
    life, better = W([1000.0, 2.0]), W([3000.0, 2.0])
    upgraded = one(
        life, E([0.1]), upgrade={"at": 250.0, "reliability": better}
    )
    assert upgraded.vesely_rate() == one(better, E([0.1])).vesely_rate()


@pytest.mark.parametrize(
    "name",
    [
        "koon",
        "nested_one_level",
        "inspected",
        "tested, taking time",
        "degrading capacity",
        "standby group",
        "common cause, tested",
        "a call-out crew",
    ],
)
def test_it_is_the_frequency_over_the_availability(kinds, name):
    rbd = kinds[name]
    x = np.array([0.5, 60.0, 113.0, 400.0])
    np.testing.assert_allclose(
        rbd.vesely_rate(x=x) * rbd.point_availability(x),
        rbd.failure_frequency(x),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        rbd.vesely_rate() * rbd.mean_availability(),
        rbd.system_failure_frequency(),
        rtol=1e-12,
    )


def test_what_is_refused():
    # A top event that a repair can bring about needs the repairs' rates
    # too.
    part = {"reliability": E([1e-3]), "repairability": E([0.1])}
    tree = FaultTree(
        {"top": ("and", ["a", "up"]), "up": ("not", ["b"])},
        {"a": part, "b": part},
    )
    for t in (None, 50.0):
        with pytest.raises(NotImplementedError, match="NOT gates"):
            tree.vesely_rate(t)
    # On a calendar the failures are not followed at an instant, and the
    # long run stands.
    block = one(
        W([1000.0, 2.0]),
        E([0.1]),
        preventive={"policy": "block", "interval": 100.0},
    )
    with pytest.raises(NotImplementedError, match="on a calendar"):
        block.vesely_rate(x=50.0)
    assert block.vesely_rate() == pytest.approx(
        block.system_failure_frequency() / block.mean_availability()
    )
    # A system that is not repaired has a hazard rate, and is told of it.
    life = W([1000.0, 2.0])
    for system in (
        FaultTree({"top": ("or", ["a"])}, {"a": life}),
        Network({"a": ("s", "t", life)}, "s", "t"),
    ):
        for t in (None, 50.0):
            with pytest.raises(routes.Refused, match=r"\(hf gives"):
                system.vesely_rate(t)
        assert system.hf(50.0) > 0.0


def test_a_system_all_but_never_up_has_no_rate():
    """Three tested parts in series, before their first test: once one's
    chance of being up is lost in the rounding of 1, so is the system's, and
    its rate went off, to 0 or without bound. A small chance made of larger
    ones is not lost."""
    tests = {"interval": 100.0, "duration": "instant"}
    lives = [surv.Gamma.from_params([2.0, 2.0]), E([0.4]), E([0.5])]
    parts = {
        name: {
            "reliability": life,
            "repairability": E([1.0]),
            "inspection": tests,
        }
        for name, life in zip("abc", lives)
    }
    chain = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")]
    x = np.array([10.0, 20.0, 30.0, 40.0])
    want = sum(life.hf(x) for life in lives)
    drawn = RepairableRBD(chain, parts)
    tree = FaultTree({"top": ("or", ["a", "b", "c"])}, parts)
    for rate in (lambda x: drawn.vesely_rate(x=x), tree.vesely_rate):
        with pytest.warns(UserWarning, match="lost in the rounding"):
            given = rate(x)
        np.testing.assert_allclose(given[0], want[0], rtol=1e-6)
        assert np.isnan(given[1:]).all()
        with pytest.warns(UserWarning, match="lost in the rounding"):
            assert np.isnan(rate(30.0))
    names = [str(n) for n in range(20)]
    part = {"reliability": E([0.4]), "repairability": E([0.01])}
    line = ["s", *names, "t"]
    many = RepairableRBD(list(zip(line, line[1:])), dict.fromkeys(names, part))
    assert many.point_availability(100.0) < 1e-30
    np.testing.assert_allclose(many.vesely_rate(x=100.0), 20 * 0.4)
    twice = RepairableRBD([("s", 1), (1, 2), (2, "t")], {1: many, 2: many})
    with pytest.warns(UserWarning, match="lost in the rounding"):
        assert np.isnan(twice.vesely_rate(x=100.0))
