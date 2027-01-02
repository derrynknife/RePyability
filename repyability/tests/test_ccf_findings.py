"""What tests have found of a common-cause group's members says how likely
the others are to have failed since, unseen, when its analyses start from the
members' states: a member found failed may have been struck by a cause that
struck them too, and one that has worked all along was struck by none.

The reference counts what each cause may have done before 0 out of the states'
words alone, by inclusion and exclusion over the members found failed: no
chain, and nothing of RePyability's."""

import itertools
import math

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import (
    MGL,
    BetaFactor,
    CCFGroup,
    FaultTree,
    NodeState,
    PerfectReliability,
    RepairableRBD,
    Shocks,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params
X = surv.ExactEventTime.from_params
EVERY = 1000.0


def chances(causes, clear, unseen, found, own=None):
    """The chance that the members in each set of those with an ``unseen``
    window have failed by 0, and no others, given that each of the members
    in ``found`` failed in its window and that none failed while in ``clear``:
    windows as ``{member: (from, to)}``, in time before 0. ``causes``:
    ``[(rate, members)]``, each member's own among them; or its own may be
    of any life, with the chance ``own[member]`` that it does not end in its
    window."""
    own = {} if own is None else own
    windows = [*clear.values(), *unseen.values(), *found.values()]
    edges = sorted({edge for window in windows for edge in window})

    def spared(members):
        """That none of ``members`` failed in its window."""
        hazard = 0.0
        for late, early in zip(edges, edges[1:]):
            held = {
                member
                for kind in (clear, unseen, found)
                for member, (start, stop) in kind.items()
                if stop <= late
                and early <= start
                and (kind is clear or member in members)
            }
            hazard += (early - late) * math.fsum(
                rate for rate, struck in causes if held & set(struck)
            )
        return math.exp(-hazard) * math.prod(own.get(m, 1.0) for m in members)

    def sets(of):
        return itertools.chain.from_iterable(
            itertools.combinations(of, k) for k in range(len(of) + 1)
        )

    def joint(failed, spares):
        return math.fsum(
            (-1) ** len(some) * spared({*spares, *some})
            for some in sets([*failed, *found])
        )

    each = {
        frozenset(failed): joint(failed, set(unseen) - set(failed))
        for failed in sets(unseen)
    }
    total = math.fsum(each.values())
    return {failed: chance / total for failed, chance in each.items()}


def under_test(rate=2e-4, repair=E([1 / 24.0]), offset=None, test=None):
    inspection = {"interval": EVERY}
    if offset is not None:
        inspection["offset"] = offset
    if test is not None:
        inspection["duration"] = test
    life = E([rate]) if isinstance(rate, float) else rate
    return {
        "reliability": life,
        "repairability": repair,
        "inspection": inspection,
    }


def grouped(model, spec, names="ab"):
    """The members in parallel, in a group of ``model``."""
    edges = [edge for name in names for edge in (("s", name), (name, "t"))]
    specs = spec if isinstance(spec, dict) and names[0] in spec else None
    return RepairableRBD(
        edges,
        specs or dict.fromkeys(names, spec),
        ccf_groups=[CCFGroup(list(names), model)],
    )


def split(share, rate, members="ab"):
    """A beta factor group's causes."""
    return [
        (share * rate, tuple(members)),
        *(((1 - share) * rate, (member,)) for member in members),
    ]


def test_one_found_failed_says_that_the_other_may_have_too():
    # a found failed now, last seen working a whole interval ago; b, 5,000 h
    # old, last tested 800 h ago.
    rate, share, since = 2e-4, 0.1, 800.0
    rbd = grouped(BetaFactor(share), under_test(rate))
    state = {
        "a": NodeState(alive=False),
        "b": NodeState(age=5000.0, since_scheduled=since),
    }
    both = -math.expm1(-share * rate * since)
    own = (1 - share) * rate
    a = -math.expm1(-own * EVERY)
    right = (both + (1 - both) * a * -math.expm1(-own * since)) / (
        both + (1 - both) * a
    )
    down = float(rbd.point_unavailability(0.0, state=state))
    assert down == pytest.approx(right, rel=1e-12)
    # Far more than b's chance alone.
    assert down > 1.4 * -math.expm1(-rate * since)
    # And by the reference.
    each = chances(
        split(share, rate),
        {"b": (5000.0, since)},
        {"b": (since, 0.0)},
        {"a": (EVERY, 0.0)},
    )
    assert each[frozenset("b")] == pytest.approx(right, rel=1e-12)


def test_as_a_fault_tree_is_updated():
    # Both last tested an interval ago and a found failed: a fault tree of
    # the same group over the interval says the same of b.
    rate, share = 1e-4, 0.2
    rbd = grouped(BetaFactor(share), under_test(rate))
    state = {
        "a": NodeState(alive=False),
        "b": NodeState(age=3000.0, since_scheduled=EVERY),
    }
    tree = FaultTree(
        {"top": ("and", ["a", "b"])},
        {"a": E([rate]), "b": E([rate])},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(share, basis="rate"))],
    )
    given = tree.conditional_probabilities(EVERY).given_occurred["a"]
    assert float(rbd.point_unavailability(0.0, state=state)) == pytest.approx(
        float(given), rel=1e-9
    )


def test_one_found_working_says_that_no_cause_struck_it():
    # a in service for long and just found working: nothing that strikes it
    # has struck b since b's last test, whose own causes alone may have.
    rate, share, since = 2e-4, 0.3, 800.0
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": under_test(rate), "b": under_test(rate)},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(share))],
    )
    state = {
        "a": NodeState(age=5000.0, since_scheduled=0.0),
        "b": NodeState(age=5000.0, since_scheduled=since),
    }
    assert float(rbd.point_unavailability(0.0, state=state)) == pytest.approx(
        -math.expm1(-(1 - share) * rate * since), rel=1e-12
    )
    # But put into service now, a says nothing of before.
    state["a"] = NodeState()
    assert float(rbd.point_unavailability(0.0, state=state)) == pytest.approx(
        -math.expm1(-rate * since), rel=1e-12
    )


#: Causes of three members' failures: the model, and its causes.
RATE = 3e-4
THREE = {
    "MGL": (
        MGL(0.2, 0.4),
        [
            *((0.8 * RATE, (m,)) for m in "abc"),
            *(
                (0.2 * 0.6 / 2 * RATE, pair)
                for pair in itertools.combinations("abc", 2)
            ),
            (0.2 * 0.4 * RATE, tuple("abc")),
        ],
    ),
    "Shocks": (
        Shocks(1e-4, 0.5, lethal_rate=2e-5),
        [
            *((RATE + 1e-4 / 8, (m,)) for m in "abc"),
            *((1e-4 / 8, pair) for pair in itertools.combinations("abc", 2)),
            (1e-4 / 8 + 2e-5, tuple("abc")),
        ],
    ),
}
#: States of them, with what each says: when each was clear of failures, when
#: it may have failed unseen, and when one found failed did.
STATES = {
    "one found by its last test, 40 ago": (
        {
            "a": NodeState(alive=False, down_for=40.0, since_scheduled=40.0),
            "b": NodeState(age=9000.0, since_scheduled=300.0),
            "c": NodeState(age=9000.0, since_scheduled=700.0),
        },
        {"b": (1040.0, 300.0), "c": (1040.0, 700.0)},
        {"b": (300.0, 0.0), "c": (700.0, 0.0)},
        {"a": (1040.0, 40.0)},
    ),
    "one found between its tests": (
        {
            "a": NodeState(alive=False, down_for=5.0, since_scheduled=400.0),
            "b": NodeState(age=9000.0, since_scheduled=300.0),
            "c": NodeState(age=9000.0, since_scheduled=700.0),
        },
        {"b": (700.0, 300.0)},
        {"b": (300.0, 0.0), "c": (700.0, 0.0)},
        {"a": (400.0, 5.0)},
    ),
    "one found between its tests, a test due since": (
        {
            "a": NodeState(alive=False, down_for=130.0, since_scheduled=30.0),
            "b": NodeState(age=9000.0, since_scheduled=900.0),
            "c": NodeState(age=9000.0, since_scheduled=0.0),
        },
        {"b": (1030.0, 900.0), "c": (1030.0, 0.0)},
        {"b": (900.0, 0.0)},
        {"a": (1030.0, 130.0)},
    ),
    "one whose repair missed a test": (
        {
            "a": NodeState(alive=False, down_for=1030.0, since_scheduled=30.0),
            "b": NodeState(age=9000.0, since_scheduled=900.0),
            "c": NodeState(age=1500.0, since_scheduled=0.0),
        },
        {"b": (2030.0, 900.0), "c": (1500.0, 0.0)},
        {"b": (900.0, 0.0)},
        # (The test before its repair, 30 + 1000 ago, found it.)
        {"a": (2030.0, 1030.0)},
    ),
    "two found": (
        {
            "a": NodeState(alive=False, down_for=40.0, since_scheduled=40.0),
            "b": NodeState(alive=False, since_scheduled=0.0),
            "c": NodeState(age=9000.0, since_scheduled=700.0),
        },
        {"c": (1040.0, 700.0)},
        {"c": (700.0, 0.0)},
        {"a": (1040.0, 40.0), "b": (1000.0, 0.0)},
    ),
    "one found, one put into service since": (
        {
            "a": NodeState(alive=False, since_scheduled=0.0),
            "b": NodeState(age=600.0, since_scheduled=900.0),
            "c": NodeState(age=800.0, since_scheduled=700.0),
        },
        {"c": (800.0, 700.0)},
        {"b": (600.0, 0.0), "c": (700.0, 0.0)},
        {"a": (1000.0, 0.0)},
    ),
    "one found, itself put into service since its last test": (
        {
            "a": NodeState(age=500.0, alive=False, since_scheduled=0.0),
            "b": NodeState(age=9000.0, since_scheduled=900.0),
            "c": NodeState(age=9000.0, since_scheduled=100.0),
        },
        {"c": (900.0, 100.0)},
        {"b": (900.0, 0.0), "c": (100.0, 0.0)},
        {"a": (500.0, 0.0)},
    ),
    "one long in service found": (
        {
            "a": NodeState(age=2500.0, alive=False, since_scheduled=0.0),
            "b": NodeState(age=9000.0, since_scheduled=100.0),
            "c": NodeState(age=9000.0, since_scheduled=1000.0),
        },
        {"b": (1000.0, 100.0)},
        {"b": (100.0, 0.0), "c": (1000.0, 0.0)},
        {"a": (1000.0, 0.0)},
    ),
    "all working, tested in turn": (
        {
            "a": NodeState(age=9000.0, since_scheduled=100.0),
            "b": NodeState(age=9000.0, since_scheduled=400.0),
            "c": NodeState(age=700.0, since_scheduled=900.0),
        },
        {"a": (700.0, 100.0), "b": (700.0, 400.0)},
        {"a": (100.0, 0.0), "b": (400.0, 0.0), "c": (700.0, 0.0)},
        {},
    ),
}


@pytest.mark.parametrize("model", THREE)
@pytest.mark.parametrize("what", STATES)
def test_the_groups_start_is_the_references(model, what):
    given, causes = THREE[model]
    state, clear, unseen, found = STATES[what]
    each = chances(causes, clear, unseen, found)
    for some in itertools.chain.from_iterable(
        itertools.combinations("abc", k) for k in (1, 2, 3)
    ):
        # A series of some of the members, up where none of them is down, and
        # the others beside a way round them.
        nodes = ["j", *some, "t"]
        rbd = RepairableRBD(
            [("s", "j"), *zip(nodes, nodes[1:])]
            + [
                edge
                for m in "abc"
                if m not in some
                for edge in (("s", m), (m, "j"))
            ],
            {
                **dict.fromkeys("abc", under_test(RATE, E([1 / 200.0]))),
                "j": PerfectReliability,
            },
            ccf_groups=[CCFGroup(list("abc"), given)],
        )
        right = 0.0
        if not set(some) & set(found):
            right = math.fsum(
                chance
                for failed, chance in each.items()
                if not set(failed) & set(some)
            )
        assert float(
            rbd.point_availability(0.0, state=state)
        ) == pytest.approx(right, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("model", THREE)
@pytest.mark.parametrize(
    "what",
    [
        "one found by its last test, 40 ago",
        "two found",
        "one found, one put into service since",
        "all working, tested in turn",
    ],
)
def test_the_simulation_starts_as_the_exact_values_do(model, what):
    given, causes = THREE[model]
    state = STATES[what][0]
    rbd = grouped(given, under_test(RATE), "abc")
    stop = 90.0
    exact = rbd.mission_unavailability(stop, state=state)
    run = rbd.availability(
        stop,
        mc_samples=20_000,
        seed=11,
        state=state,
        control_variate=False,
        conditional=False,
    )
    interval = run.mean_availability_interval()
    off = (1.0 - interval.estimate) - exact
    assert abs(off) < 4.0 * interval.standard_error


def test_members_of_lives_that_wear():
    # Simulated alone: what a's own life says of its failure is its own
    # law's, given its age, and the shocks are the reference's.
    life = W([3000.0, 2.5])
    shocks = Shocks(2e-4, 0.5)
    rbd = grouped(shocks, under_test(life, repair=X([500.0])))
    state = {
        "a": NodeState(age=2600.0, alive=False, since_scheduled=0.0),
        "b": NodeState(age=2500.0, since_scheduled=800.0),
    }

    def lasts(age, until):
        return float((life.sf([until]) / life.sf([age]))[0])

    each = chances(
        [(5e-5, ("a", "b")), (5e-5, ("a",)), (5e-5, ("b",))],
        {"b": (1000.0, 800.0)},
        {"b": (800.0, 0.0)},
        {"a": (1000.0, 0.0)},
        own={"a": lasts(1600.0, 2600.0), "b": lasts(1700.0, 2500.0)},
    )
    # (Neither is repaired within a moment: b down at 0 stays so.)
    run = rbd.availability(
        1e-3,
        mc_samples=20_000,
        seed=5,
        state=state,
        control_variate=False,
        conditional=False,
    )
    interval = run.mean_availability_interval()
    off = (1.0 - interval.estimate) - each[frozenset("b")]
    assert abs(off) < 4.0 * interval.standard_error


def test_a_test_that_takes_time_found_it():
    # a's test began 10 ago and took 4: its repair, 6 in, is of what that
    # test found, not of something found without one.
    rbd = grouped(
        BetaFactor(0.2), under_test(RATE, repair=X([20.0]), test=X([4.0]))
    )
    b = NodeState(age=9000.0, since_scheduled=300.0)
    by_test = {
        "a": NodeState(alive=False, down_for=6.0, since_scheduled=10.0),
        "b": b,
    }
    right = chances(
        split(0.2, RATE),
        {"b": (1010.0, 300.0)},
        {"b": (300.0, 0.0)},
        {"a": (1010.0, 10.0)},
    )[frozenset("b")]
    assert float(
        rbd.point_unavailability(0.0, state=by_test)
    ) == pytest.approx(right, rel=1e-9)
    # Its repair only 2 in, something else found it, 2 ago.
    without = {
        "a": NodeState(alive=False, down_for=2.0, since_scheduled=10.0),
        "b": b,
    }
    right = chances(
        split(0.2, RATE),
        {"b": (1010.0, 300.0)},
        {"b": (300.0, 0.0)},
        {"a": (10.0, 2.0)},
    )[frozenset("b")]
    assert float(
        rbd.point_unavailability(0.0, state=without)
    ) == pytest.approx(right, rel=1e-9)


def test_states_that_cannot_be_together_are_refused():
    # Every failure is shared: a cannot have failed while b worked on.
    rbd = grouped(BetaFactor(1.0), under_test(RATE))
    state = {
        "a": NodeState(alive=False, down_for=40.0, since_scheduled=40.0),
        "b": NodeState(age=9000.0, since_scheduled=10.0),
    }
    with pytest.raises(ValueError, match="cannot all be right"):
        rbd.point_availability(0.0, state=state)
    with pytest.raises(ValueError, match="cannot all be right"):
        rbd.availability(10.0, mc_samples=10, seed=0, state=state)


def test_a_failure_seen_beside_one_that_is_not_is_refused():
    # a's failure is seen as it comes, 40 ago, and b may have failed with it.
    plain = {"reliability": E([RATE]), "repairability": E([1 / 24.0])}
    rbd = grouped(Shocks(1e-4, 0.5), {"a": plain, "b": under_test(RATE)})
    state = {
        "a": NodeState(alive=False, down_for=40.0),
        "b": NodeState(age=900.0, since_scheduled=300.0),
    }
    with pytest.raises(NotImplementedError, match="which was seen"):
        rbd.availability(10.0, mc_samples=10, seed=0, state=state)
    state["b"] = NodeState(age=900.0, since_scheduled=30.0)
    rbd.availability(10.0, mc_samples=10, seed=0, state=state)


@pytest.mark.parametrize(
    "down",
    [{"a": 7.0, "b": 3.0}, {"a": 7.0}, {}],
    ids=["two failed", "one failed", "none"],
)
def test_failures_seen_as_they_come_say_nothing_of_the_others(down):
    """Where every failure is seen as it comes, one that is up has not failed
    since: two that failed at different times are two repairs under way, as
    their four states written out have them."""
    own, shared, mends = 0.9 / 500, 0.1 / 500, 1 / 20
    plain = {"reliability": E([1 / 500]), "repairability": E([mends])}
    model = BetaFactor(0.1, basis="rate")
    rbd = grouped(model, {"a": plain, "b": dict(plain)})
    # None down, a, b, and both.
    moves = np.array(
        [
            [0.0, own, own, shared],
            [mends, 0.0, 0.0, own + shared],
            [mends, 0.0, 0.0, own + shared],
            [0.0, mends, mends, 0.0],
        ]
    )
    np.fill_diagonal(moves, -moves.sum(axis=1))
    state = {
        member: NodeState(alive=False, down_for=ago)
        for member, ago in down.items()
    }
    at = ("a" in down) + 2 * ("b" in down)
    x = np.array([0.0, 5.0, 30.0, 200.0])
    right = [expm(moves * t)[at, 3] for t in x]
    given = rbd.point_unavailability(x, state=state)
    np.testing.assert_allclose(given, right, rtol=1e-9, atol=1e-15)
    rbd.simulate_timelines(10.0, mc_samples=10, seed=0, state=state)


@pytest.mark.parametrize("starts", [0.0, 0.5, 1.0])
def test_one_that_does_not_start_says_nothing_of_the_others(starts):
    """A failure to start, as it is called on, is no failure that a cause may
    have shared: a, last tested 300 h ago and called on now, and b, tested
    800 h ago, may have failed unseen since as likely whether a starts."""
    rate, share, ka, kb = 2e-4, 0.1, 300.0, 800.0
    rbd = grouped(BetaFactor(share), under_test(rate))
    state = {
        "a": NodeState(
            age=5000.0, since_scheduled=ka, start_probability=starts
        ),
        "b": NodeState(age=5000.0, since_scheduled=kb),
    }
    own, shared = (1 - share) * rate, share * rate
    # Struck together within the last 300 h (a worked until then), or not.
    b = -math.expm1(-own * kb - shared * ka)
    both = -math.expm1(-shared * ka)
    both += (1 - both) * math.expm1(-own * ka) * math.expm1(-own * kb)
    right = (1 - starts) * b + starts * both
    down = float(rbd.point_unavailability(0.0, state=state))
    assert down == pytest.approx(right, rel=1e-12)
    n = 4000
    run = rbd.simulate_timelines(1.0, mc_samples=n, seed=7, state=state)
    failed = np.mean(~(run.components["a"].up | run.components["b"].up))
    spread = math.sqrt(right * (1 - right) / n)
    assert abs(failed - right) < 4.0 * spread


def test_stepping_by_hand_starts_as_a_run_does():
    rate, share, since = 2e-4, 0.1, 800.0
    rbd = grouped(BetaFactor(share), under_test(rate))
    state = {
        "a": NodeState(alive=False),
        "b": NodeState(age=5000.0, since_scheduled=since),
    }
    exact = float(rbd.point_unavailability(0.0, state=state))
    np.random.seed(4)
    times, down = 4000, 0
    for _ in range(times):
        rbd.initialize_event_queue(1.0, state=state)
        down += not rbd.component_status["b"]
    error = math.sqrt(exact * (1 - exact) / times)
    assert abs(down / times - exact) < 4.0 * error


@pytest.mark.parametrize("repair", [E([1 / 24.0]), X([50.0])])
def test_each_members_own_failures_go_by_what_was_found(repair):
    # b and c, alike, were last tested 300 h ago, 700 h before their next:
    # each has failed by then with the chance that a's failure gives it, and
    # fails from now on at its rate while it works.
    rate, share, since = RATE, 0.2, 300.0
    spec = under_test(rate, repair=repair)
    rbd = grouped(BetaFactor(share), spec, "abc")
    state = {
        "a": NodeState(alive=False),
        "b": NodeState(age=9000.0, since_scheduled=since),
        "c": NodeState(age=9000.0, since_scheduled=since),
    }
    each = chances(
        split(share, rate, "abc"),
        {"b": (1000.0, since), "c": (1000.0, since)},
        {"b": (since, 0.0), "c": (since, 0.0)},
        {"a": (1000.0, 0.0)},
    )
    down = math.fsum(
        chance for failed, chance in each.items() if "b" in failed
    )
    events = rbd.expected_events([0.0, 400.0, 700.0 + 1e-6], state=state)
    for member in "bc":
        fails = events.node_failures[member]
        assert fails[1] == pytest.approx(
            (1 - down) * -math.expm1(-rate * 400.0), rel=1e-9
        )
        # Its next test finds it, whenever it failed.
        assert events.node_corrective[member][2] == pytest.approx(
            down + (1 - down) * -math.expm1(-rate * 700.0), rel=1e-6
        )
        # Until then it is down from its failure on.
        worked = (1 - down) * -math.expm1(-rate * 400.0) / rate
        assert events.node_downtime[member][1] == pytest.approx(
            400.0 - worked, rel=1e-9
        )
