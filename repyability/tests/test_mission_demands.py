"""Blocks that a mission's phase uses by calling on them, not by its time
(``MissionPhase(..., demands={block: n})``).

The exact values are checked by hand, against an enumeration of the
phases the blocks fail in, in exact fractions where a probability is
tiny, against the same mission written on the demands' own clock (each
phase as long as its demands, and the timed blocks' rates changed to
match), and against chains written out where blocks are on standby or
repaired; the simulation against the exact values, with seeds chosen
beforehand, and at the very times where every life is fixed.
"""

import json
import math
import warnings
from fractions import Fraction
from itertools import accumulate, product

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm

from repyability import (
    MGL,
    BetaFactor,
    BlockSetting,
    CCFGroup,
    Leg,
    MissionPhase,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RegressionNode,
    Shocks,
)
from repyability.rbd._mission_settings import Clock, DemandClock
from repyability.tests.catalogue import mission_kinds

E, W = surv.Exponential.from_params, surv.Weibull.from_params
F = surv.FixedEventProbability.from_params
X = surv.ExactEventTime.from_params
P, B = MissionPhase, BlockSetting

ONE = [("s", "a"), ("a", "t")]
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
SAMPLES = 40_000


def alone(model, phases, **options) -> PhasedMission:
    """A mission of the one block ``"a"``."""
    return PhasedMission.from_diagram(
        NonRepairableRBD(ONE, {"a": model}), phases, **options
    )


def per_demand(p: float) -> float:
    """The hazard that a demand failing with probability ``p`` spends."""
    return -math.log1p(-p)


def sf(model, x: float) -> float:
    return float(np.ravel(model.sf(x))[0])


def agrees(mission: PhasedMission, seed: int, exact=None) -> None:
    """The share of ``SAMPLES`` seeded missions that fail in each phase
    within four standard errors of its exact probability (the mission's
    own, where it is not given)."""
    if exact is None:
        exact = mission.phase_failure_probabilities()
    drawn = mission.phase_failure_probabilities(
        "simulate", mc_samples=SAMPLES, seed=seed
    )
    for phase, p in exact.items():
        error = math.sqrt(max(p * (1.0 - p), 0.0) / SAMPLES)
        assert abs(drawn[phase] - p) <= 4.0 * error + 1e-12, (
            phase,
            drawn[phase],
            p,
        )


# ----------------------------------------------------------------------
# By hand
# ----------------------------------------------------------------------


def test_a_block_that_fails_on_demand_survives_each_with_its_chance():
    # Called on twice, not at all, then three times: (1 - p)^5.
    p = 0.03
    mission = alone(
        F(p),
        [
            P("lower", 2.0, demands={"a": 2}),
            P("hold", 5.0),
            P("raise", 0.5, demands={"a": 3}),
        ],
    )
    assert mission.analysis_routes()["reliability"].route == "exact"
    assert mission.reliability() == pytest.approx((1 - p) ** 5, rel=1e-14)
    failing = mission.phase_failure_probabilities()
    assert failing["lower"] == pytest.approx(1 - (1 - p) ** 2, rel=1e-13)
    assert failing["hold"] == 0.0
    assert failing["raise"] == pytest.approx(
        (1 - p) ** 2 - (1 - p) ** 5, rel=1e-13
    )
    # Within a phase its demands are spread evenly: one in each hour of
    # the first, none in the second, six an hour in the last.
    assert mission.reliability_over_time(
        [0.0, 1.0, 2.0, 4.0, 7.25, 7.5]
    ) == pytest.approx([(1 - p) ** n for n in (0, 1, 2, 2, 3.5, 5)], rel=1e-14)
    agrees(mission, seed=1)


def test_a_life_in_cycles_ages_by_its_demands():
    # 200 cycles, none for five hours, then 300: R(500).
    cycles = W([2000.0, 1.7])
    mission = alone(
        cycles,
        [
            P("work up", 2.0, demands={"a": 200}),
            P("rest", 5.0, demands={"a": 0}),
            P("run", 0.5, demands={"a": 300}),
        ],
    )
    assert mission.reliability() == pytest.approx(sf(cycles, 500), rel=1e-14)
    failing = mission.phase_failure_probabilities()
    assert failing["rest"] == 0.0
    # 300 from the 200 it has done: R(500) / R(200) survive them.
    assert 1 - failing["run"] / sf(cycles, 200) == pytest.approx(
        sf(cycles, 500) / sf(cycles, 200), rel=1e-13
    )
    agrees(mission, seed=2)


def test_a_phase_that_does_not_name_a_life_wears_it_by_its_time():
    # A valve that a phase of 4 hours works once an hour, its life in
    # cycles being then as good as in hours, and one strokes 3 times.
    cycles = W([20.0, 1.7])
    mission = alone(
        cycles, [P("strokes", 0.5, demands={"a": 3}), P("hourly", 4.0)]
    )
    assert mission.reliability() == pytest.approx(sf(cycles, 7), rel=1e-14)
    assert mission.reliability_over_time(2.5) == pytest.approx(
        sf(cycles, 5), rel=1e-14
    )
    agrees(mission, seed=3)


VOTED = [
    ("s", "a"),
    ("s", "b"),
    ("s", "c"),
    ("a", "v"),
    ("b", "v"),
    ("c", "v"),
    ("v", "g"),
    ("s", "d"),
    ("d", "g"),
    ("g", "t"),
]


def voted() -> PhasedMission:
    """Two of three blocks used on demand (two that fail at each with a
    probability, one with a life in cycles) beside a timed one: both the
    three and it are needed at the ends, and either between."""
    diagram = NonRepairableRBD(
        VOTED,
        {
            "a": F(0.02),
            "b": F(0.05),
            "c": W([30.0, 1.6]),
            "d": E([0.004]),
            "v": PerfectReliability,
            "g": PerfectReliability,
        },
        k={"v": 2, "g": 2},
    )
    return PhasedMission.from_diagram(
        diagram,
        [
            P("lower", 0.5, demands={"a": 1, "b": 1, "c": 1}),
            P("hold", 40.0, demands={"c": 0}, k={"g": 1}),
            P("raise", 1.5, demands={"a": 3, "b": 2, "c": 4}),
        ],
    )


def enumerated(held=None):
    """Every combination of the phases the blocks of ``voted`` fail in
    (None: in none), with its probability and the phase the mission then
    fails in, each block's own phases by hand; a block in ``held`` in the
    phase given for certain."""
    survives = {
        "a": lambda n: 0.98**n,
        "b": lambda n: 0.95**n,
        "c": lambda n: math.exp(-((n / 30.0) ** 1.6)),
        "d": lambda t: math.exp(-0.004 * t),
    }
    uses = {
        "a": (1, 0, 3),
        "b": (1, 0, 2),
        "c": (1, 0, 4),
        "d": (0.5, 40.0, 1.5),
    }
    chances = {}
    for node, life in survives.items():
        ends = [life(used) for used in accumulate(uses[node])]
        chances[node] = {
            j: before - after
            for j, (before, after) in enumerate(zip([1.0, *ends], ends))
        }
        chances[node][None] = ends[-1]
    for node, phase in (held or {}).items():
        chances[node] = {phase: 1.0}
    needed = (2, 1, 2)
    for phases in product(*chances.values()):
        fails_in = dict(zip(chances, phases))
        chance = math.prod(chances[n][j] for n, j in fails_in.items())
        lost = None
        for j, k in enumerate(needed):
            up = {n: i is None or i > j for n, i in fails_in.items()}
            three = up["a"] + up["b"] + up["c"] >= 2
            if three + up["d"] < k:
                lost = j
                break
        yield fails_in, chance, lost


def test_two_of_three_on_demand_beside_a_timed_block_by_enumeration():
    mission = voted()
    states = list(enumerated())
    assert len(states) == 4**4
    lost = [
        math.fsum(chance for _, chance, phase in states if phase == j)
        for j in range(3)
    ]
    assert list(mission.phase_failure_probabilities().values()) == (
        pytest.approx(lost, rel=1e-12)
    )
    assert mission.unreliability() == pytest.approx(math.fsum(lost), rel=1e-13)
    assert mission.reliability() == pytest.approx(
        math.fsum(chance for _, chance, phase in states if phase is None),
        rel=1e-14,
    )
    agrees(mission, seed=4)


def test_the_importances_of_blocks_on_demand_by_enumeration():
    mission = voted()
    failing = math.fsum(c for _, c, phase in enumerated() if phase is not None)
    birnbaum = mission.birnbaum_importance()
    vesely = mission.fussell_vesely()
    cuts = [
        {(n, ("lower", "hold", "raise").index(name)) for n, name in cut}
        for cut in mission.minimal_cut_sets()
    ]
    for node in "abcd":
        # Working throughout, against failed from the first phase.
        works, fails = (
            math.fsum(c for _, c, p in enumerated({node: j}) if p is None)
            for j in (None, 0)
        )
        assert birnbaum[node] == pytest.approx(works - fails, rel=1e-12)
        # Some cut set that names it has occurred.
        named = [cut for cut in cuts if any(n == node for n, _ in cut)]
        occurred = math.fsum(
            chance
            for fails_in, chance, _ in enumerated()
            if any(
                all(
                    fails_in[n] is not None and fails_in[n] <= j
                    for n, j in cut
                )
                for cut in named
            )
        )
        assert vesely[node] == pytest.approx(occurred / failing, rel=1e-12)


@pytest.mark.parametrize("state", ["working", "standby"])
def test_a_block_is_held_failed_from_the_first_phase_to_call_on_it(state):
    # Both are needed at first, where the one is not called on and so
    # cannot fail; then either. Failed from the second phase, it leaves
    # the timed one alone: it matters where that lasts 4 hours and not
    # the next 10.
    rate = 0.03
    diagram = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": F(0.2), "b": E([rate]), "v": PerfectReliability},
        k={"v": 1},
    )
    mission = PhasedMission.from_diagram(
        diagram,
        [
            P("both", 4.0, k={"v": 2}, demands={"a": 0}),
            P("either", 10.0, demands={"a": 3}, blocks={"b": state}),
        ],
    )
    four, ten = math.exp(-rate * 4.0), math.exp(-rate * 10.0)
    assert mission.birnbaum_importance() == pytest.approx(
        {"a": four * (1 - ten), "b": 1.0}, rel=1e-13
    )
    if state == "working":
        # The timed one fails in either phase or in neither; the other,
        # in the second or not at all.
        assert mission.structural_importance() == pytest.approx(
            {"a": 1 / 3, "b": 1.0}, rel=1e-13
        )


@pytest.mark.parametrize("p", [1e-12, 3e-13, 1e-15])
def test_a_tiny_probability_keeps_its_digits(p):
    # 1 - (1 - p)^3 in exact arithmetic, on the very float p is.
    mission = alone(
        F(p),
        [P("one", 2.0, demands={"a": 1}), P("two", 3.0, demands={"a": 2})],
    )
    exact = 1 - (1 - Fraction(p)) ** 3
    assert mission.unreliability() == pytest.approx(float(exact), rel=1e-14)
    first = mission.phase_failure_probabilities()["one"]
    assert first == pytest.approx(p, rel=1e-14)


def test_two_of_three_that_fail_once_in_a_million_demands():
    # Two of three down of 5 demands each: 3 q^2 (1 - q) + q^3, q = 1 - (1
    # - p)^5, about 7.5e-11 of missions; in one demand, 3e-12.
    p = 1e-6
    edges = [(n, "v") for n in "abc"] + [("s", n) for n in "abc"]
    diagram = NonRepairableRBD(
        [*edges, ("v", "t")],
        {**dict.fromkeys("abc", F(p)), "v": PerfectReliability},
        k={"v": 2},
    )
    calls = [dict.fromkeys("abc", n) for n in (1, 4)]
    mission = PhasedMission.from_diagram(
        diagram, [P(j, 1.0, demands=n) for j, n in enumerate(calls)]
    )

    def two_down(n):
        q = 1 - (1 - Fraction(p)) ** n
        return float(3 * q**2 * (1 - q) + q**3)

    assert mission.unreliability() == pytest.approx(two_down(5), rel=1e-14)
    assert mission.phase_failure_probabilities()[0] == pytest.approx(
        two_down(1), rel=1e-14
    )


# ----------------------------------------------------------------------
# Against the demands' own clock
# ----------------------------------------------------------------------

#: Each phase's hours, and how many times it calls on the blocks used on
#: demand; the timed block's failure rate an hour.
HOURS, CALLS, RATE = (0.5, 40.0, 1.5), (3, 8, 2), 0.004
THREE = [("s", n) for n in "abd"] + [(n, "v") for n in "abd"] + [("v", "t")]
CYCLES, CHANCE = W([25.0, 1.8]), 0.04


def on_demands(scale: float = 1.0) -> PhasedMission:
    """A life in cycles, a block that fails on demand and a timed one
    (``scale`` the unit of time), of which each phase needs so many."""
    diagram = NonRepairableRBD(
        THREE,
        {
            "a": CYCLES,
            "b": F(CHANCE),
            "d": E([RATE / scale]),
            "v": PerfectReliability,
        },
        k={"v": 2},
    )
    return PhasedMission.from_diagram(
        diagram,
        [
            P(j, scale * hours, k={"v": k}, demands={"a": n, "b": n})
            for j, (hours, n, k) in enumerate(zip(HOURS, CALLS, (2, 1, 3)))
        ],
    )


def on_their_clock() -> PhasedMission:
    """The same with each phase as long as its demands: the blocks used
    on demand by time, and the timed one at its rate to a demand."""
    diagram = NonRepairableRBD(
        THREE,
        {
            "a": CYCLES,
            "b": E([per_demand(CHANCE)]),
            "d": E([RATE]),
            "v": PerfectReliability,
        },
        k={"v": 2},
    )
    return PhasedMission.from_diagram(
        diagram,
        [
            P(
                j,
                float(n),
                k={"v": k},
                blocks={"d": B(model=E([RATE * hours / n]))},
            )
            for j, (hours, n, k) in enumerate(zip(HOURS, CALLS, (2, 1, 3)))
        ],
    )


#: The clocks at the same instants, a share of each phase through it.
SHARES = (0.0, 0.3, 0.75)
TIMES = [
    start + share * hours
    for start, hours in zip(accumulate((0.0, *HOURS)), HOURS)
    for share in SHARES
]
READINGS = [
    start + share * n
    for start, n in zip(accumulate((0.0, *CALLS)), CALLS)
    for share in SHARES
]


@pytest.mark.parametrize(
    "method",
    [
        "reliability",
        "unreliability",
        "phase_failure_probabilities",
        "birnbaum_importance",
        "improvement_potential",
        "risk_achievement_worth",
        "risk_reduction_worth",
        "criticality_importance",
        "fussell_vesely",
        "differential_importance",
        "joint_importance",
        "structural_importance",
    ],
)
def test_an_exact_value_is_that_on_the_demands_clock(method):
    found = getattr(on_demands(), method)()
    expected = getattr(on_their_clock(), method)()
    if isinstance(expected, float):
        assert found == pytest.approx(expected, rel=1e-13)
    else:
        assert dict(found) == pytest.approx(dict(expected), rel=1e-12)


def test_the_mission_over_its_time_is_that_on_the_demands_clock():
    mission, clock = on_demands(), on_their_clock()
    assert mission.reliability_over_time(TIMES) == pytest.approx(
        clock.reliability_over_time(READINGS), rel=1e-13
    )
    # A density is to the hour, not to the demand.
    pace = np.repeat(np.divide(CALLS, HOURS), len(SHARES))
    assert mission.df(TIMES) == pytest.approx(
        pace * clock.df(READINGS), rel=1e-9
    )
    # The B10 life is at the same share of the same phase.
    b10 = clock.bx_life(10)
    phase = int(np.searchsorted(np.cumsum(CALLS), b10))
    share = (b10 - sum(CALLS[:phase])) / CALLS[phase]
    assert mission.bx_life(10) == pytest.approx(
        sum(HOURS[:phase]) + share * HOURS[phase], rel=1e-9
    )


def test_the_shares_of_the_failures_are_those_on_the_demands_clock():
    # Who fails the mission, and where, whatever the clock.
    mission, clock = on_demands(), on_their_clock()
    assert mission.barlow_proschan_importance() == pytest.approx(
        clock.barlow_proschan_importance(), rel=1e-8
    )
    assert mission.failure_drivers().totals == pytest.approx(
        clock.failure_drivers().totals, rel=1e-12
    )


def test_the_same_missions_are_drawn_on_either_clock():
    # The same draws fail the mission in the same phases.
    runs = [
        kind.phase_failure_probabilities(
            "simulate", mc_samples=SAMPLES, seed=5
        )
        for kind in (on_demands(), on_their_clock())
    ]
    assert runs[0] == runs[1]
    agrees(on_demands(), seed=6)


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_no_result_depends_on_the_unit_of_time(scale):
    mission, scaled = on_demands(), on_demands(scale)
    assert scaled.unreliability() == pytest.approx(
        mission.unreliability(), rel=1e-13
    )
    times = np.array(TIMES)
    assert scale * scaled.df(scale * times) == pytest.approx(
        mission.df(times), rel=1e-9
    )
    for method in ("mean_time_to_failure", "expected_mission_time"):
        assert getattr(scaled, method)() == pytest.approx(
            scale * getattr(mission, method)(), rel=1e-9
        )
    assert scaled.barlow_proschan_importance() == pytest.approx(
        mission.barlow_proschan_importance(), rel=1e-8
    )


def test_the_mission_s_mean_times_by_hand():
    # A phase of T hours that calls n times on a block failing with p at
    # each is one of a constant rate, n (-ln(1 - p)) / T an hour.
    p = 0.2
    mission = alone(
        F(p),
        [P("one", 4.0, demands={"a": 2}), P("two", 1.0, demands={"a": 3})],
    )
    first, second = per_demand(p) * 2 / 4.0, per_demand(p) * 3 / 1.0
    through = math.exp(-first * 4.0)
    ends = math.exp(-first * 4.0 - second)
    ran = (1 - through) / first + (through - ends) / second
    assert mission.expected_mission_time() == pytest.approx(ran, rel=1e-9)
    # Of the missions that fail: what is left of it without the others'
    # 5 hours.
    assert mission.mean_time_to_failure() == pytest.approx(
        (ran - 5.0 * ends) / (1 - ends), rel=1e-9
    )
    assert mission.df([1.0, 4.5]) == pytest.approx(
        [
            first * math.exp(-first),
            second * through * math.exp(-0.5 * second),
        ],
        rel=1e-9,
    )
    assert mission.bx_life(30) == pytest.approx(
        -math.log(0.7) / first, rel=1e-9
    )


def test_a_life_that_starts_after_some_demands():
    # No failure before 3 demands, then 0.5 of hazard to each: with 8 in
    # 4 hours, from an hour and a half on.
    mission = alone(
        E([0.5], gamma=3.0),
        [P("one", 4.0, demands={"a": 8}), P("two", 1.0, demands={"a": 1})],
    )
    assert mission.reliability() == pytest.approx(math.exp(-3.0), rel=1e-14)
    ran = 1.5 - math.expm1(-2.5) - math.exp(-2.5) * math.expm1(-0.5) / 0.5
    assert mission.expected_mission_time() == pytest.approx(ran, rel=1e-9)
    assert mission.df([1.0, 2.0, 4.5]) == pytest.approx(
        [0.0, math.exp(-0.5), 0.5 * math.exp(-2.75)], rel=1e-9
    )


# ----------------------------------------------------------------------
# A block that a phase stresses too
# ----------------------------------------------------------------------


def test_a_factor_on_the_hazard_is_one_on_each_demand():
    # A phase at f times the hazard has its survival S made S^f: each of
    # its demands is survived with (1 - p)^f.
    p, f = 0.03, 2.5
    harder = E([per_demand(p)], hr=f)
    mission = alone(
        F(p),
        [
            P("warm", 3.0, demands={"a": 2}),
            P("cold", 1.0, demands={"a": 3}, blocks={"a": B(model=harder)}),
        ],
    )
    assert mission.reliability() == pytest.approx(
        (1 - p) ** (2 + 3 * f), rel=1e-14
    )
    agrees(mission, seed=7)


@pytest.fixture(scope="module")
def cycled():
    """Cycles to failure at loads of 1 and 2: a proportional hazards and
    an accelerated life fit."""
    rng = np.random.default_rng(3)
    load = np.repeat([1.0, 2.0], 60)
    cycles = 100.0 / load**1.5 * rng.weibull(2.0, load.size)
    return {
        "ph": surv.WeibullPH.fit(cycles, Z=load[:, None]),
        "aft": surv.WeibullAFT.fit(cycles, Z=load[:, None]),
    }


def stressed(model) -> PhasedMission:
    """10 demands at a load of 1, 20 at 2, and 5 at 1 again."""
    heavy = B(covariates=[2.0])
    return alone(
        RegressionNode(model, covariates=[1.0]),
        [
            P("light", 3.0, demands={"a": 10}),
            P("heavy", 0.2, demands={"a": 20}, blocks={"a": heavy}),
            P("light again", 7.0, demands={"a": 5}),
        ],
    )


def hazard(model, load: float, cycles: float) -> float:
    return float(np.ravel(model.Hf([cycles], [[load]]))[0])


def test_a_load_that_multiplies_the_hazard_on_demand(cycled):
    # Proportional hazards: at f times the hazard, the 20 demands from
    # the 10th are survived with S^f, S theirs at the first load.
    model = cycled["ph"]
    f = hazard(model, 2.0, 1.0) / hazard(model, 1.0, 1.0)
    assert f > 1.5
    calm = math.exp(hazard(model, 1.0, 10.0) - hazard(model, 1.0, 30.0))
    mission = stressed(model)
    failing = mission.phase_failure_probabilities()
    survived = 1 - failing["heavy"] / (1 - failing["light"])
    assert survived == pytest.approx(calm**f, rel=1e-12)
    after = hazard(model, 1.0, 35.0) - hazard(model, 1.0, 30.0)
    assert mission.reliability() == pytest.approx(
        math.exp(-hazard(model, 1.0, 10.0)) * calm**f * math.exp(-after),
        rel=1e-12,
    )
    agrees(mission, seed=8)


def test_a_load_that_speeds_the_wear_on_demand(cycled):
    # Accelerated life: each demand at the second load wears as r at the
    # first, so 10, 20 and 5 demands wear as 10 + 20 r + 5.
    model = cycled["aft"]
    quantile = [
        float(np.ravel(model.qf(0.5, np.array([[load]])))[0])
        for load in (1.0, 2.0)
    ]
    r = quantile[0] / quantile[1]
    assert r > 1.5
    mission = stressed(model)
    assert mission.reliability() == pytest.approx(
        math.exp(-hazard(model, 1.0, 15.0 + 20.0 * r)), rel=1e-12
    )
    agrees(mission, seed=9)


# ----------------------------------------------------------------------
# Blocks guaranteed, not needed, on standby
# ----------------------------------------------------------------------


def test_a_guaranteed_block_ages_by_its_demands():
    # 2 cycles, 3 that cannot fail it, and 1: R(2) R(6) / R(5).
    cycles = W([6.0, 2.2])
    mission = alone(
        cycles,
        [
            P("one", 4.0, demands={"a": 2}),
            P("sure", 1.0, demands={"a": 3}, blocks={"a": "guaranteed"}),
            P("two", 2.0, demands={"a": 1}),
        ],
    )
    assert mission.reliability() == pytest.approx(
        sf(cycles, 2) * sf(cycles, 6) / sf(cycles, 5), rel=1e-14
    )
    assert mission.phase_failure_probabilities()["sure"] == 0.0
    agrees(mission, seed=10)


def test_a_block_not_needed_is_still_called_on():
    # It can fail in the phase that does without it, and is then found
    # failed as the next one starts.
    p = 0.1
    mission = alone(
        F(p),
        [
            P("spin up", 1.0, demands={"a": 2}, blocks={"a": "not_needed"}),
            P("go", 1.0, demands={"a": 1}),
        ],
    )
    assert mission.phase_failure_probabilities() == pytest.approx(
        {"spin up": 0.0, "go": 1 - (1 - p) ** 3}, rel=1e-14
    )
    assert mission.reliability_over_time([0.99, 1.0]) == pytest.approx(
        [1.0, (1 - p) ** 2], rel=1e-14
    )
    agrees(mission, seed=11)


def spare(phases, q=1.0, f=0.0, a=None, b=None) -> PhasedMission:
    """Block ``"a"`` with ``"b"`` its spare in every phase, called on as
    ``phases`` say: each its name, hours, and the demands on both."""
    how = B(state="standby", start_probability=q, dormancy_factor=f)
    diagram = NonRepairableRBD(PAIR, {"a": a or F(0.2), "b": b or F(0.2)})
    return PhasedMission.from_diagram(
        diagram,
        [
            P(name, hours, demands={"a": n, "b": n}, blocks={"b": how})
            for name, hours, n in phases
        ],
    )


LEGS = [("one", 4.0, 2), ("two", 3.0, 0), ("three", 0.5, 3)]


@pytest.mark.parametrize("f", [0.0, 0.3, 1.0])
def test_a_spare_takes_over_the_demands_left(f):
    # The hazard of the mission's 5 demands, L, is met by the block and
    # then by its spare: the pair of one constant rate, on their clock.
    # Cold, e^-L (1 + L); warm, e^-L (1 + (1 - e^-fL) / f).
    mission = spare(LEGS, f=f)
    assert mission.analysis_routes()["reliability"].route == "exact"
    met = 5 * per_demand(0.2)
    idle = met if f == 0.0 else -math.expm1(-f * met) / f
    assert mission.reliability() == pytest.approx(
        math.exp(-met) * (1 + idle), rel=1e-12
    )
    agrees(mission, seed=12)


@pytest.mark.parametrize("q, f", [(0.9, 0.0), (0.8, 0.5)])
def test_a_spare_that_may_not_start_when_called_on(q, f):
    # In one phase, it is called on once: e^-L (1 + q (1 - e^-fL) / f).
    met = 5 * per_demand(0.2)
    idle = met if f == 0.0 else -math.expm1(-f * met) / f
    assert spare([("one", 4.0, 5)], q, f).reliability() == pytest.approx(
        math.exp(-met) * (1 + q * idle), rel=1e-12
    )
    # In several, once in each: today's chain, given each phase's rate.
    how = {"state": "standby", "start_probability": q, "dormancy_factor": f}
    timed = PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": E([1.0]), "b": E([1.0])}),
        [
            P(
                name,
                hours,
                blocks={
                    "a": B(model=E([rate])),
                    "b": B(model=E([rate]), **how),
                },
            )
            for name, hours, rate in (
                ("one", 4.0, per_demand(0.2) * 2 / 4.0),
                ("two", 3.0, per_demand(0.2) * 1 / 3.0),
                ("three", 0.5, per_demand(0.2) * 3 / 0.5),
            )
        ],
    )
    legs = [("one", 4.0, 2), ("two", 3.0, 1), ("three", 0.5, 3)]
    mission = spare(legs, q, f)
    assert mission.phase_failure_probabilities() == pytest.approx(
        timed.phase_failure_probabilities(), rel=1e-12
    )
    times = [1.0, 4.0, 6.5, 7.1, 7.5]
    assert mission.reliability_over_time(times) == pytest.approx(
        timed.reliability_over_time(times), rel=1e-13
    )
    assert mission.birnbaum_importance() == pytest.approx(
        timed.birnbaum_importance(), rel=1e-12
    )
    assert mission.mean_time_to_failure() == pytest.approx(
        timed.mean_time_to_failure(), rel=1e-10
    )
    assert [p.takeovers for p in mission.summary().phases] == [
        pytest.approx(p.takeovers, rel=1e-12) for p in timed.summary().phases
    ]
    agrees(mission, seed=13)


def test_a_spare_s_life_in_cycles_on_the_demands_clock():
    # Lives that wear on standby are simulated: the missions drawn are
    # those of phases as long as their demands.
    cycles = W([6.0, 2.2])
    legs = [("one", 4.0, 2), ("two", 3.0, 3), ("three", 0.5, 1)]
    mission = spare(legs, 0.8, 0.5, cycles, cycles)
    assert mission.analysis_routes()["reliability"].route == "refused"
    how = B(state="standby", start_probability=0.8, dormancy_factor=0.5)
    clock = PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": cycles, "b": cycles}),
        [P(name, float(n), blocks={"b": how}) for name, _, n in legs],
    )
    runs = [
        kind.phase_failure_probabilities(
            "simulate", mc_samples=SAMPLES, seed=14
        )
        for kind in (mission, clock)
    ]
    assert runs[0] == runs[1]
    assert 0.05 < sum(runs[0].values()) < 0.95


def test_a_block_and_its_spare_on_clocks_of_their_own():
    # Lives that wear out, simulated, against an integral over when the
    # block fails: called on 5 times in 3 hours, then worn by the hour
    # for 6. Its warm spare waits by the hour, then for 12 cycles, and
    # from then on is as old as f of what its clock read when the block
    # failed, and all it reads since.
    f, block, cycles = 0.4, W([7.0, 1.7]), W([20.0, 1.5])
    how = {"b": B(state="standby", dormancy_factor=f)}
    mission = PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": block, "b": cycles}),
        [
            P("one", 3.0, demands={"a": 5}, blocks=how),
            P("two", 6.0, demands={"b": 12}, blocks=how),
        ],
    )

    def read(t):
        """What the block's clock and the spare's read at ``t`` hours."""
        return (5 * t / 3, t) if t < 3 else (5 + t - 3, 3 + 2 * (t - 3))

    def lasts(until):
        def taken_over(t):
            block_reads, spare_reads = read(t)
            pace = 5 / 3 if t < 3 else 1.0
            age = f * spare_reads + read(until)[1] - spare_reads
            fails = pace * float(np.ravel(block.df(block_reads))[0])
            return fails * sf(cycles, age)

        pieces = [(0.0, 3.0), (3.0, until)] if until > 3 else [(0.0, until)]
        return sf(block, read(until)[0]) + sum(
            quad(taken_over, *piece, epsrel=1e-10)[0] for piece in pieces
        )

    exact = {"one": 1 - lasts(3.0), "two": lasts(3.0) - lasts(9.0)}
    assert exact["one"] > 0.01 and exact["two"] > 0.3
    agrees(mission, seed=22, exact=exact)


def test_a_spare_beside_the_demand_its_partner_fails():
    # One demand, on a pair: called on with its partner, the spare must
    # fail it too; on standby, it takes over what is left of it.
    p = 0.2
    pair = NonRepairableRBD(PAIR, {"a": F(p), "b": F(p)})
    both = PhasedMission.from_diagram(
        pair, [P("go", 1.0, demands={"a": 1, "b": 1})]
    )
    assert both.unreliability() == pytest.approx(p**2, rel=1e-14)
    h = per_demand(p)
    assert spare([("go", 1.0, 1)]).unreliability() == pytest.approx(
        1 - math.exp(-h) * (1 + h), rel=1e-12
    )


# ----------------------------------------------------------------------
# Blocks repaired during the phases
# ----------------------------------------------------------------------


def test_repairs_by_the_chain_written_out():
    # A block that fails on demand beside a timed one, both repaired: the
    # first's rate is its demands' in each phase.
    p, rate, back_a, back_b = 0.1, 0.05, 0.5, 0.25
    legs = [("one", 10.0, 4), ("two", 6.0, 0), ("three", 5.0, 1)]
    mission = PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": F(p), "b": E([rate])}),
        [P(name, hours, demands={"a": n}) for name, hours, n in legs],
        repairability={"a": E([back_a]), "b": E([back_b])},
    )
    assert mission.analysis_routes()["reliability"].route == "exact"
    up = np.array([1.0, 0.0, 0.0])  # both up, a down, b down
    failing = {}
    for name, hours, n in legs:
        by_a = per_demand(p) * n / hours
        moves = np.array(
            [
                [-(by_a + rate), by_a, rate],
                [back_a, -(back_a + rate), 0.0],
                [back_b, 0.0, -(back_b + by_a)],
            ]
        )
        after = up @ expm(moves * hours)
        failing[name] = up.sum() - after.sum()
        up = after
    assert mission.reliability() == pytest.approx(up.sum(), rel=1e-12)
    assert mission.phase_failure_probabilities() == pytest.approx(
        failing, rel=1e-10
    )
    agrees(mission, seed=15)


def test_a_block_is_not_called_on_while_it_is_repaired():
    # It lasts 3 demands: 2 in the 10 hours of the first phase, none in
    # the 5 of the second, and one in 2 hours of the third, whose 4 come
    # in 8 hours: it fails at 17. Back at 20, it meets one and a half by
    # the phase's end at 23, and the rest in 3 hours of the fourth, of 2
    # in 4: it fails again at 26.
    def run(other, **options):
        return PhasedMission.from_diagram(
            NonRepairableRBD(PAIR, {"a": X([3.0]), "b": X([other])}),
            [
                P("one", 10.0, demands={"a": 2}),
                P("two", 5.0, demands={"a": 0}),
                P("three", 8.0, demands={"a": 4}),
                P("four", 4.0, demands={"a": 2}),
            ],
            **options,
        )

    def until(mission, time):
        """Whether the mission fails at the time (to a millionth)."""
        return mission.reliability_over_time(
            [time - 1e-6, time + 1e-6], "simulate", mc_samples=4, seed=16
        ).tolist() == [1.0, 0.0]

    assert until(run(12.0), 17.0)
    repaired = {"repairability": {"a": X([3.0])}}
    # The other gives out at 18, with it still down, and at 21, up.
    assert until(run(18.0, **repaired), 18.0)
    assert until(run(21.0, **repaired), 26.0)


# ----------------------------------------------------------------------
# Common-cause groups
# ----------------------------------------------------------------------


def paired(p, phases, group) -> PhasedMission:
    return PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": F(p), "b": F(p)}),
        phases,
        ccf_groups=CCFGroup(["a", "b"], group),
    )


BOTH = [
    P("one", 4.0, demands={"a": 2, "b": 2}),
    P("two", 1.0),
    P("three", 2.0, demands={"a": 1, "b": 1}),
]


def test_a_shared_cause_has_its_share_of_each_demand():
    # The pair fails at a demand by the shared cause, a share beta of its
    # hazard, or each on its own: S^beta (1 - (1 - S^(1-beta))^2), S = (1
    # - p)^3.
    p, beta = 0.1, 0.2
    mission = paired(p, BOTH, BetaFactor(beta, basis="rate"))
    s = (1 - p) ** 3
    assert mission.reliability() == pytest.approx(
        s**beta * (1 - (1 - s ** (1 - beta)) ** 2), rel=1e-13
    )
    # Nothing fails in the phase that calls on neither.
    assert mission.phase_failure_probabilities()["two"] == 0.0
    agrees(mission, seed=17)


def test_shocks_strike_in_time_whatever_the_demands():
    # At 0.05 an hour over the 7 hours, both at once.
    p = 0.1
    mission = paired(p, BOTH, Shocks(0.05, 1.0))
    s = (1 - p) ** 3
    assert mission.reliability() == pytest.approx(
        math.exp(-0.05 * 7.0) * (1 - (1 - s) ** 2), rel=1e-13
    )
    agrees(mission, seed=18)


def test_every_cause_of_a_group_on_the_demands_clock():
    # Three members, a cause for each pair and one for all.
    p, group = 0.1, CCFGroup(list("abd"), MGL(0.2, 0.4, basis="rate"))
    lives = [
        {**dict.fromkeys("abd", model), "v": PerfectReliability}
        for model in (F(p), E([per_demand(p)]))
    ]
    legs = [("one", 0.5, 3), ("two", 9.0, 1), ("three", 2.0, 2)]
    mission, clock = (
        PhasedMission.from_diagram(
            NonRepairableRBD(THREE, models, k={"v": 2}),
            phases,
            ccf_groups=group,
        )
        for models, phases in zip(
            lives,
            (
                [P(j, t, demands=dict.fromkeys("abd", n)) for j, t, n in legs],
                [P(j, float(n)) for j, _, n in legs],
            ),
        )
    )
    assert mission.phase_failure_probabilities() == pytest.approx(
        clock.phase_failure_probabilities(), rel=1e-12
    )
    assert mission.birnbaum_importance() == pytest.approx(
        clock.birnbaum_importance(), rel=1e-12
    )


@pytest.mark.parametrize("demands", [{"a": 2}, {"a": 2, "b": 1}])
def test_members_that_split_a_rate_are_called_on_alike(demands):
    phases = [P("go", 4.0, demands=demands)]
    with pytest.raises(ValueError, match="call on the members of .* alike"):
        paired(0.1, phases, BetaFactor(0.2, basis="rate"))
    # Shocks have a rate of their own, whatever their members do. The
    # second member fails with 0.1 either way: at its one demand, or, with
    # no phase calling on it, once in the mission, as without demands.
    mission = paired(0.1, phases, Shocks(0.05, 1.0))
    assert mission.reliability() == pytest.approx(
        math.exp(-0.05 * 4.0) * (1 - (1 - 0.9**2) * 0.1), rel=1e-13
    )


# ----------------------------------------------------------------------
# A phase of no duration, none of its demands, and certain failures
# ----------------------------------------------------------------------


def test_demands_in_a_phase_of_no_duration_come_at_one_instant():
    # A launch: 4 hours, two demands at once, 3 hours more.
    p, rate = 0.03, 0.05
    mission = PhasedMission.from_diagram(
        NonRepairableRBD(SERIES, {"a": F(p), "b": E([rate])}),
        [P("wait", 4.0), P("fire", 0.0, demands={"a": 2}), P("fly", 3.0)],
    )
    step = (1 - p) ** 2
    assert mission.reliability() == pytest.approx(
        step * math.exp(-rate * 7.0), rel=1e-14
    )
    assert mission.phase_failure_probabilities()["fire"] == pytest.approx(
        math.exp(-rate * 4.0) * (1 - step), rel=1e-13
    )
    assert mission.reliability_over_time([3.999, 4.0]) == pytest.approx(
        [math.exp(-rate * 3.999), math.exp(-rate * 4.0) * step], rel=1e-14
    )
    # The mission's time, by its phases; the B20 life, at the step.
    fly = (math.exp(-rate * 4.0) - math.exp(-rate * 7.0)) / rate
    assert mission.expected_mission_time() == pytest.approx(
        -math.expm1(-rate * 4.0) / rate + step * fly, rel=1e-9
    )
    assert mission.bx_life(20) == pytest.approx(4.0, rel=1e-12)
    agrees(mission, seed=19)
    with pytest.raises(NotImplementedError, match="'fire' has no duration"):
        mission.barlow_proschan_importance()
    routes = mission.analysis_routes()
    assert routes["barlow_proschan_importance"].route == "refused"
    assert routes["reliability"].route == "exact"


def test_a_phase_of_no_duration_calls_on_no_block_of_a_chain():
    go = [P("go", 0.0, demands={"a": 1})]
    diagram = NonRepairableRBD(PAIR, {"a": F(0.1), "b": E([0.01])})
    with pytest.raises(ValueError, match="'go' has no duration.*repaired"):
        PhasedMission.from_diagram(diagram, go, repairability={"b": E([0.5])})
    waits = P("on", 1.0, blocks={"b": "standby"})
    with pytest.raises(ValueError, match="'go' has no duration.*standby"):
        PhasedMission.from_diagram(diagram, [*go, waits])
    # Calling on none of them, it may.
    none = P("go", 0.0, demands={"a": 0})
    mission = PhasedMission.from_diagram(diagram, [none, waits])
    assert mission.phase_failure_probabilities()["go"] == 0.0


def test_a_unit_dead_on_arrival_is_found_when_first_called_on():
    cycles = W([50.0, 2.0], f0=0.1)
    mission = alone(
        cycles,
        [P("out", 5.0, demands={"a": 0}), P("on", 1.0, demands={"a": 2})],
    )
    assert mission.phase_failure_probabilities() == pytest.approx(
        {"out": 0.0, "on": 1 - 0.9 * math.exp(-((2 / 50.0) ** 2))}, rel=1e-13
    )
    assert mission.reliability_over_time([4.9, 5.0]) == pytest.approx(
        [1.0, 0.9], rel=1e-14
    )
    agrees(mission, seed=20)


def test_a_repaired_unit_dead_on_arrival_is_found_when_called_on():
    # The other gives out at 4 hours; it is found dead at 5, as the first
    # phase to call on it starts, though its repair takes 3.
    mission = PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": X([0.0]), "b": X([4.0])}),
        [P("out", 5.0, demands={"a": 0}), P("on", 9.0, demands={"a": 1})],
        repairability={"a": X([3.0])},
    )
    assert mission.reliability_over_time(
        [4.5, 4.999, 5.0], "simulate", mc_samples=4, seed=21
    ).tolist() == [1.0, 1.0, 0.0]


@pytest.mark.parametrize("method", ["exact", "simulate"])
@pytest.mark.parametrize("p", [0.0, 1.0])
def test_a_block_that_never_or_always_fails_on_demand(p, method):
    mission = alone(
        F(p), [P("out", 2.0), P("go", 5.0, demands={"a": 3}), P("on", 1.0)]
    )
    assert mission.phase_failure_probabilities(method) == {
        "out": 0.0,
        "go": p,
        "on": 0.0,
    }


# ----------------------------------------------------------------------
# A mission with no demands
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", sorted(k for k in mission_kinds() if "demand" not in k)
)
def test_a_mission_with_no_demands_reads_the_mission_s_own_times(name):
    # Each block's clock hands back the very array it is given, at a pace
    # of 1, so no value can change by a bit.
    mission = mission_kinds()[name]
    times = np.array([0.0, 7.0, mission.duration])
    phases = mission._phase_of(times)
    for life in mission._lives.values():
        clock = life.clock
        assert type(clock) is Clock
        assert clock.read(phases, times) is times
        assert clock.when(0, times) is times
        assert clock.lasting(0, times) is times
        assert clock.fails(times) is times
        assert clock.span(1, 3.0, 5.0) == (3.0, 5.0)
        assert clock.pace(1) == 1.0 and clock.used(1) and clock.begun(1)


#: The catalogue's missions as they were before a phase could call on a
#: block: the probability of failing in each phase, where it is exact, and
#: how many of 5,000 missions of seed 3 fail in each.
BEFORE = {
    "common_cause": ((0.3787362599379672, 0.18395031732067924), (1912, 905)),
    "models": ((0.260874585208901, 0.41767434393636355), (1322, 2119)),
    "repair": (None, (1930, 862)),
    "repair_exact": ((0.6321204061643773, 0.11555472996173244), (3192, 603)),
    "settings": ((0.646545793220164, 0.1010033051960404), (3280, 490)),
    "shocks": ((0.3995041719915161, 0.17361672235405967), (1993, 885)),
    "standby": (None, (943, 1120)),
    "standby_exact": ((0.2366466141375732, 0.5401894995695915), (1204, 2704)),
    "standby_models": (None, (1185, 1080)),
}


@pytest.mark.parametrize("name", sorted(BEFORE))
def test_a_mission_with_no_demands_is_as_it_was(name):
    mission, (exact, counts) = mission_kinds()[name], BEFORE[name]
    drawn = mission.phase_failure_probabilities(
        "simulate", mc_samples=5000, seed=3
    )
    assert [round(5000 * share) for share in drawn.values()] == list(counts)
    if exact is not None:
        # To the last bits of another machine's exponentials.
        failing = mission.phase_failure_probabilities()
        assert list(failing.values()) == pytest.approx(exact, rel=1e-14)


def test_only_a_block_called_on_has_a_clock_of_its_own():
    lives = voted()._lives
    assert [
        node
        for node, life in lives.items()
        if isinstance(life.clock, DemandClock)
    ] == ["a", "b", "c"]


# ----------------------------------------------------------------------
# What is refused
# ----------------------------------------------------------------------


@pytest.mark.parametrize("count", [-1, 1.5, True, "once", math.nan, None])
def test_the_demands_are_whole_numbers(count):
    with pytest.raises(
        ValueError, match="demands on block 'a'.*two in series"
    ):
        P("go", 1.0, demands={"a": count})
    assert P("go", 1.0, demands={"a": 2.0}).demands == {"a": 2}


def test_a_phase_calls_on_the_diagram_s_blocks():
    diagram = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "again"), ("again", "t")],
        {"a": F(0.1), "b": PerfectReliability, "again": "a"},
    )
    for node, why in (
        ("z", "is not a node of the diagram"),
        ("again", "is a repeat of 'a'"),
        ("b", "is the input or output node, or a junction"),
        ("s", "is the input or output node, or a junction"),
    ):
        phases = [P("go", 1.0, demands={node: 1})]
        with pytest.raises(ValueError, match=f"the demands on block .*{why}"):
            PhasedMission.from_diagram(diagram, phases)


def test_a_diagram_of_probabilities_is_called_on_part_by_part():
    inner = NonRepairableRBD(PAIR, {"a": F(0.1), "b": F(0.1)})
    with pytest.raises(ValueError, match="Draw them as blocks of the diagram"):
        alone(inner, [P("go", 1.0, demands={"a": 2})])
    # One of lives has a life in demands of its own.
    lives = NonRepairableRBD(PAIR, {"a": W([9.0, 2.0]), "b": W([5.0, 2.0])})
    mission = alone(lives, [P("go", 1.0, demands={"a": 2})])
    assert mission.reliability() == pytest.approx(sf(lives, 2.0), rel=1e-14)


def test_a_phase_s_own_chance_is_given_as_its_life_in_demands():
    with pytest.raises(ValueError, match=r"Exponential.from_params\(\[-ln"):
        B(model=F(0.1))


def test_a_campaign_s_leg_refuses_a_mission_with_demands():
    for count in (0, 1):
        mission = alone(W([9.0, 2.0]), [P("go", 1.0, demands={"a": count})])
        with pytest.raises(ValueError, match="calls on some of its blocks"):
            Leg("out", mission)


# ----------------------------------------------------------------------
# Units, saving, levers, the summary
# ----------------------------------------------------------------------


def test_a_life_in_cycles_is_in_no_unit_of_time():
    hours, cycles = W([1000, 2], unit="hours"), W([300, 2], unit="cycles")
    # Read alone, the diagram takes one time for both.
    with pytest.warns(UserWarning, match="diagram's models .* 'cycles'"):
        diagram = NonRepairableRBD(SERIES, {"a": cycles, "b": hours})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mission = PhasedMission.from_diagram(
            diagram,
            [
                P("go", 5.0, demands={"a": 20}),
                P("rest", 5.0, demands={"a": 0}),
            ],
        )
    assert mission.unit == "hours"
    # A phase that uses it by time compares it with the others.
    with pytest.warns(UserWarning, match="mission's models .* 'cycles'"):
        PhasedMission.from_diagram(
            diagram, [P("go", 5.0, demands={"a": 20}), P("rest", 5.0)]
        )


@pytest.mark.parametrize(
    "mission",
    [
        voted,
        on_demands,
        lambda: spare(LEGS, 0.8, 0.5),
        lambda: paired(0.1, BOTH, BetaFactor(0.2, basis="rate")),
    ],
    ids=["voted", "three", "spare", "common cause"],
)
def test_a_mission_with_demands_is_saved_and_loaded(mission):
    mission = mission()
    text = mission.to_json()
    again = PhasedMission.from_json(text)
    assert json.loads(again.to_json()) == json.loads(text)
    assert again.reliability() == mission.reliability()
    assert [phase.demands for phase in again._settings] == [
        phase.demands for phase in mission._settings
    ]


def test_the_demands_are_saved_as_given():
    # Not those a phase does not name; and a mission with none has none.
    mission = voted()
    saved = mission.to_dict()["phases"]
    assert [phase["demands"] for phase in saved] == [
        [{"node": n, "demands": 1} for n in "abc"],
        [{"node": "c", "demands": 0}],
        [
            {"node": "a", "demands": 3},
            {"node": "b", "demands": 2},
            {"node": "c", "demands": 4},
        ],
    ]
    plain = mission_kinds()["settings"].to_dict()
    assert all("demands" not in phase for phase in plain["phases"])


def test_the_summary_says_how_often_each_block_is_called_on():
    phases = voted().summary().phases
    assert [
        {node: setting["demands"] for node, setting in phase.settings.items()}
        for phase in phases
    ] == [
        {"a": 1, "b": 1, "c": 1},
        {"c": 0},
        {"a": 3, "b": 2, "c": 4},
    ]
    assert phases[0].settings["a"]["state"] == "working"
    both = spare([("go", 1.0, 1)]).summary().phases[0].settings
    assert both["b"]["state"] == "standby" and both["b"]["demands"] == 1


def test_the_chance_at_each_demand_is_a_lever():
    # R = (1 - p)^5 e^(-0.01 * 7.5): d/dp is -5 (1 - p)^4 of it, and the
    # phases' durations wear the timed block alone.
    p = 0.03
    mission = PhasedMission.from_diagram(
        NonRepairableRBD(SERIES, {"a": F(p), "b": E([0.01])}),
        [
            P("lower", 2.0, demands={"a": 2}),
            P("hold", 5.0),
            P("raise", 0.5, demands={"a": 3}),
        ],
    )
    levers = {(lever.key, lever.name): lever for lever in mission.levers()}
    assert levers["a", "p"].value == p
    moved = mission.with_levers({("a", "p"): 0.05})
    timed = math.exp(-0.01 * 7.5)
    assert moved.reliability() == pytest.approx(0.95**5 * timed, rel=1e-14)
    slopes = mission.parameter_sensitivity()
    assert slopes["a"]["p"] == pytest.approx(
        -5 * (1 - p) ** 4 * timed, rel=1e-7
    )
    assert slopes[None]["phase.lower.duration"] == pytest.approx(
        -0.01 * (1 - p) ** 5 * timed, rel=1e-7
    )
    longer = mission.with_levers({(None, "phase.lower.duration"): 12.0})
    assert longer.reliability() == pytest.approx(
        (1 - p) ** 5 * math.exp(-0.01 * 17.5), rel=1e-14
    )
    rows = mission.tornado(ranges={("a", "p"): (0.01, 0.05)}).rows
    swing = next(row for row in rows if (row.key, row.name) == ("a", "p"))
    assert (swing.value_low, swing.value_high) == pytest.approx(
        (0.99**5 * timed, 0.95**5 * timed), rel=1e-14
    )


def test_one_demand_fewer_by_comparison():
    # Two demands against three: the missions that the third fails, p of
    # the (1 - p)^2 that come to it.
    p = 0.1
    two, three = (
        alone(F(p), [P("go", 5.0, demands={"a": n})]) for n in (2, 3)
    )
    gain = p * (1 - p) ** 2
    assert two.compare(three).method == "exact"
    assert two.compare(three).estimate == pytest.approx(gain, rel=1e-13)
    # Drawn with the same numbers, no mission survives three and not two,
    # so the differences are 0 or 1.
    drawn = two.compare(three, SAMPLES, seed=23, method="simulate")
    error = math.sqrt(gain * (1 - gain) / SAMPLES)
    assert abs(drawn.estimate - gain) <= 4.0 * error
    share = drawn.estimate
    assert drawn.standard_error == pytest.approx(
        math.sqrt(share * (1 - share) / (SAMPLES - 1)), rel=1e-9
    )
