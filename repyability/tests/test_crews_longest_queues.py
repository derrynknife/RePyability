"""The repair crews' chain with its longest queues left out: a system of too
many components for every state of its chain is worked out from one that
follows at most so many of them down at once (``_crews._cut_chain``).

What that leaves out is held to its limit here on chains small enough to be
followed whole, and the systems it is for to closed forms: where every repair
ends at one rate, whatever it is of, the chance that just the components ``S``
are down goes as the product of their failure rates over the repair's, times
the orders they may have failed in, over the crews at work as each came."""

import itertools
import math

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.rbd import _crew_chain, _crews
from repyability.rbd._crew_chain import solve, state_count


def exponential(rate):
    return surv.Exponential.from_params([rate])


def pairs(failures, repairs, crews, **more):
    """Units in pairs, one pair after another: each works while one of its
    two does."""
    names = [f"u{k}" for k in range(len(failures))]
    components = {
        name: {
            "reliability": exponential(failure),
            "repairability": (
                "instant" if repair == math.inf else exponential(repair)
            ),
        }
        for name, failure, repair in zip(names, failures, repairs)
    }
    edges, before = [], "in"
    for k in range(0, len(names), 2):
        after = f"j{k}"
        components[after] = PerfectReliability
        for name in names[k : k + 2]:
            edges += [(before, name), (name, after)]
        before = after
    return RepairableRBD(
        [*edges, (before, "out")], components, repair_crews=crews, **more
    )


def two_of(failures, repairs, crews, **more):
    """Units of which all but one have to work."""
    names = [f"u{k}" for k in range(len(failures))]
    components = {
        name: {
            "reliability": exponential(failure),
            "repairability": exponential(repair),
        }
        for name, failure, repair in zip(names, failures, repairs)
    }
    components["vote"] = PerfectReliability
    edges = [("in", name) for name in names]
    edges += [(name, "vote") for name in names] + [("vote", "out")]
    return RepairableRBD(
        edges,
        components,
        k={"vote": len(names) - 1},
        repair_crews=crews,
        **more,
    )


def drawn(rng, units):
    """Rates, priorities, crews and a call-out crew of some units."""
    failures = list(rng.uniform(0.01, 1.0, units))
    repairs = list(rng.uniform(0.2, 2.0, units))
    priorities = list(map(float, rng.integers(0, int(rng.integers(1, 4)), 9)))
    if rng.random() < 0.3:
        repairs[int(rng.integers(units))] = math.inf
    crews = int(rng.integers(1, 3))
    call = int(rng.integers(1, 3)) if rng.random() < 0.3 else 0
    return failures, repairs, priorities[:units], crews, call


@pytest.mark.parametrize("seed", range(40))
def test_the_states_of_shorter_queues_are_counted(seed):
    """The count, in closed form, against the states found."""
    rng = np.random.default_rng(seed)
    units = int(rng.integers(3, 7))
    failures, repairs, priorities, crews, call = drawn(rng, units)
    for most in (0, *range(crews + call, units + 1)):
        chain = solve(
            range(units),
            failures,
            repairs,
            priorities,
            crews,
            call,
            most=most,
        )
        assert len(chain.states) == state_count(
            priorities,
            [r == math.inf for r in repairs],
            crews,
            call,
            most=most,
        )
        if most:
            assert (~chain.up).sum(axis=1).max() <= most


def furthest(whole, cut):
    """The most that the chance of any set of states is off by: what the
    states that are likelier in the ``cut`` chain have too much."""
    place = {
        state: k for k, state in enumerate(zip(whole.states, whole.phases))
    }
    own = [place[state] for state in zip(cut.states, cut.phases)]
    return lambda whole_p, cut_p: float(
        np.maximum(cut_p - whole_p[own], 0.0).sum()
    )


@pytest.mark.parametrize("seed", range(40))
def test_no_chance_is_off_by_more_than_the_limit(seed):
    """Over random chains, the heavily loaded among them: in the long run by
    no more than the chain says (``missed``), and over time by no more than
    that times how much likelier the start is than in the long run."""
    rng = np.random.default_rng(seed)
    units = int(rng.integers(3, 6))
    failures, repairs, priorities, crews, call = drawn(rng, units)
    given = failures, repairs, priorities, crews, call
    whole = solve(range(units), *given)
    assert whole.missed == 0.0
    last = math.inf
    for most in range(crews + call, units):
        cut = solve(range(units), *given, most=most)
        off = furthest(whole, cut)
        found = off(whole.probabilities, cut.probabilities)
        assert found <= cut.missed * (1 + 1e-9) + 1e-14
        assert cut.missed < last
        last = cut.missed
        # From new, and from a unit down.
        for start in (0, 1):
            place = zip(whole.states, whole.phases)
            first = list(place).index((cut.states[start], cut.phases[start]))
            limit = cut.missed / cut.probabilities[start]
            for time in (0.1, 1.0, 5.0, 30.0):
                there = expm(time * whole.generator.toarray())[first]
                here = expm(time * cut.generator.toarray())[start]
                assert off(there, here) <= limit * (1 + 1e-9) + 1e-12


def test_what_is_left_out_may_come_early():
    """Over time from new, what the chain ignores can come sooner than in the
    long run: one unit fails and is repaired often, and the other is hardly
    ever back. At 2 hours it ignores failures at 1.5 times its long run's
    rate, so that the long run's limit by itself would not be one."""
    cut = solve("ab", [1.0, 10.0], [0.1, 0.001], [0.0, 0.0], 2, most=1)
    rate = (cut.up * np.array([1.0, 10.0])).sum(axis=1)
    rate[cut.up.all(axis=1)] = 0.0  # with both up, a failure is followed
    early = expm(2.0 * cut.generator.toarray())[0] @ rate
    assert early > 1.5 * (cut.probabilities @ rate)


def values(rbd, state):
    """Values of the system and of its units, in the long run and over time
    (the system's from the ``state``)."""
    times = np.array([1.0, 30.0, 400.0, 9000.0])
    found = {
        "unavailability": rbd.mean_unavailability(),
        "frequency": rbd.system_failure_frequency(),
        "at times": rbd.point_unavailability(times, state=state),
        "over windows": rbd.mission_unavailability(times, state=state),
        "failures": rbd.expected_failures(times, state=state),
    }
    for name, value in {
        "availability": rbd.node_availability(),
        "birnbaum": rbd.birnbaum_importance(),
        "criticality": rbd.criticality_importance(),
        "fussell_vesely": rbd.fussell_vesely(),
        "potential": rbd.improvement_potential(),
        "worth": rbd.risk_achievement_worth(),
        "birnbaum over time": rbd.birnbaum_importance(x=times),
    }.items():
        found[name] = np.array(
            [value[node] for node in sorted(value) if node[0] == "u"]
        )
    found["availability"] = 1.0 - found["availability"]
    return found


@pytest.mark.parametrize(
    "build, crews, more",
    [
        (pairs, 1, {}),
        (pairs, 2, {}),
        (two_of, 1, {}),
        (two_of, 2, {"priorities": [2.0, 1.0, 1.0, 0.0, 0.0, 0.0]}),
        (pairs, 1, {"call_out": {"when_waiting": 2, "fee": 1.0}}),
        (pairs, 1, {"instant": True}),
    ],
)
def test_a_system_against_its_whole_chain(monkeypatch, build, crews, more):
    """Six units whose repairs take about 0.1% of their lives: every value to
    the share it is held to, over the long run, from new and from a unit
    down."""
    rng = np.random.default_rng(3)
    failures = list(1 / np.exp(rng.uniform(np.log(5e3), np.log(3e4), 6)))
    repairs = list(rng.uniform(0.05, 0.2, 6))
    more = dict(more)
    if more.pop("instant", False):
        repairs[2] = math.inf
    priorities = more.pop("priorities", None)

    def made():
        rbd = build(failures, repairs, crews, **more)
        if priorities:
            components = {
                name: (
                    {**spec, "priority": priorities[int(name[1:])]}
                    if name[0] == "u"
                    else spec
                )
                for name, spec in rbd._init_args["components"].items()
            }
            rbd = RepairableRBD(**{**rbd._init_args, "components": components})
        return rbd

    state = {"u1": NodeState(alive=False)}
    whole = made()
    expected = values(whole, state)
    states = _crews._queue(whole).states(whole._cache)
    monkeypatch.setattr(_crew_chain, "MOST_STATES", states - 1)
    cut = made()
    found = values(cut, state)
    chain = _crews._crew_chain(cut)
    assert chain.missed > 0.0 and len(chain.states) < states
    for name, value in expected.items():
        np.testing.assert_allclose(
            found[name], value, rtol=_crews._MAY_MISS, atol=1e-15, err_msg=name
        )


def of_one_rate(failures, repair, crews):
    """The chance of each set of units being down just by itself, in closed
    form, for repairs that all end at the rate ``repair``."""
    chances = {}
    for size in range(len(failures) + 1):
        at_work = math.prod(min(j, crews) for j in range(1, size + 1))
        orders = math.factorial(size) / at_work
        for down in itertools.combinations(range(len(failures)), size):
            chances[down] = orders * math.prod(
                failures[k] / repair for k in down
            )
    whole = math.fsum(chances.values())
    return {down: chance / whole for down, chance in chances.items()}


@pytest.mark.parametrize("units, crews", [(8, 1), (10, 1), (10, 2), (12, 3)])
def test_many_units_against_the_closed_form(units, crews):
    """Units none alike in pairs, whose chain has up to a thousand million
    states, against the chance of each set of them being down."""
    rng = np.random.default_rng(units + crews)
    failures = list(1 / np.exp(rng.uniform(np.log(4e3), np.log(4e4), units)))
    repair = 1 / 20.0
    chances = of_one_rate(failures, repair, crews)
    # The system is down with both units of a pair down.
    fatal = {
        down: any({k, k + 1} <= set(down) for k in range(0, units, 2))
        for down in chances
    }
    unavailability = math.fsum(c for d, c in chances.items() if fatal[d])
    rbd = pairs(failures, [repair] * units, crews)
    assert rbd.mean_unavailability() == pytest.approx(unavailability, rel=5e-4)
    # It fails as the second unit of a pair does.
    fails = math.fsum(
        chance * failures[k]
        for down, chance in chances.items()
        if not fatal[down]
        for k in range(units)
        if k not in down and k ^ 1 in down
    )
    assert rbd.system_failure_frequency() == pytest.approx(fails, rel=5e-4)
    found = rbd.node_availability()
    slopes = rbd.parameter_sensitivity()
    for k in range(units):
        own = math.fsum(c for down, c in chances.items() if k in down)
        assert 1 - found[f"u{k}"] == pytest.approx(own, rel=5e-4)
        # The chance of a set goes as the failure rates of its units, so the
        # slope in one's is how its being down goes with the system's.
        both = math.fsum(
            c for down, c in chances.items() if k in down and fatal[down]
        )
        assert -slopes[f"u{k}"]["reliability.failure_rate"] == pytest.approx(
            (both - unavailability * own) / failures[k], rel=5e-4
        )
    # Held, a unit takes no crew from the others.
    importance = rbd.birnbaum_importance()
    others = of_one_rate(failures[1:], repair, crews)
    critical = math.fsum(
        chance
        for units_down, chance in others.items()
        if 0 in units_down  # the unit it is a pair with
        and not any(
            {k, k + 1} <= set(units_down) for k in range(1, units - 1, 2)
        )
    )
    assert importance["u0"] == pytest.approx(critical, rel=1e-3)


def test_the_states_are_found_once_for_every_slope(monkeypatch):
    """The states do not turn on the rates, and finding them takes most of
    the time: in the long run and over a window alike, a chain with other
    rates has those of the first."""
    counted = []
    found = _crew_chain._enumerate
    monkeypatch.setattr(
        _crew_chain, "_enumerate", lambda *a: counted.append(a) or found(*a)
    )
    rbd = pairs([1e-3, 2e-3, 3e-3, 4e-3], [0.1, 0.2, 0.1, 0.2], 1)
    assert len(rbd.parameter_sensitivity()) == 5
    assert len(counted) == 2  # with one crew, and with one more
    assert len(rbd.parameter_sensitivity(window=100.0)) == 5
    assert len(counted) == 3  # with one more crew again


def test_the_routes_say_what_is_left_out():
    failures = [1 / (1000.0 * k) for k in range(1, 11)]
    rbd = pairs(failures, [0.1] * 10, 2)
    routes = rbd.analysis_routes()
    for name in (
        "mean_availability",
        "system_failure_frequency",
        "birnbaum_importance",
        "fussell_vesely",
        "tornado",
    ):
        assert routes[name].route == "numerical", name
        assert "components down at once" in routes[name].reason, name
    assert "components down at once" in routes["mission_availability"].reason
    # Fewer units are followed whole.
    assert (
        pairs(failures[:6], [0.1] * 6, 2)
        .analysis_routes()["mean_availability"]
        .route
        == "exact"
    )


def test_what_needs_every_state_is_refused():
    """The crews' states, and the chance of each capacity, turn on queues
    that are left out."""
    rbd = pairs([1e-3] * 10, [0.1] * 10, 2, capacity={"u0": 5.0})
    assert 0 < rbd.mean_unavailability() < 1e-2
    with pytest.raises(NotImplementedError, match="each state of the crews"):
        rbd.crew_states()
    with pytest.raises(NotImplementedError, match="each capacity"):
        rbd.capacity_distribution()
    with pytest.raises(NotImplementedError, match="each capacity"):
        rbd.point_capacity([10.0])
    routes = rbd.analysis_routes()
    assert routes["crew_states"].route == "refused"
    assert routes["capacity_distribution"].route == "refused"


def test_queues_that_matter_are_not_left_out():
    """Of ten units of which one is enough, the system is down with all of
    them down; and under a heavy load long queues are likely."""
    names = [f"u{k}" for k in range(10)]
    unit = {"reliability": exponential(1e-3), "repairability": exponential(1)}
    edges = [("in", name) for name in names] + [(n, "out") for n in names]
    parallel = RepairableRBD(edges, dict.fromkeys(names, unit), repair_crews=1)
    with pytest.raises(
        NotImplementedError, match="up to 10 components have to be followed"
    ):
        parallel.mean_unavailability()
    assert parallel.analysis_routes()["mean_availability"].route == "refused"
    loaded = pairs([1e-2] * 10, [0.1] * 10, 1)
    with pytest.raises(NotImplementedError, match="most it can, may put"):
        loaded.mean_unavailability()
