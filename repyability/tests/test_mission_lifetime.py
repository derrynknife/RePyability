"""A phased mission's life over its profile (UC-80): the density, the
B-life, the mean time to failure of the missions that fail, the tornado
and the structural importance, against the use case's closed forms."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import (
    BetaFactor,
    BlockSetting,
    CCFGroup,
    MissionPhase,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
)
from repyability.rbd import phased_mission

RATE = 1 / 200.0
ENGINE = surv.Exponential.from_params([RATE])


def twin(engine=ENGINE, scale: float = 1.0) -> PhasedMission:
    """UC-80's aircraft: both engines to take off (0.5 h) and land (0.5
    h), either to cruise (20 h); ``scale`` the unit of time."""
    both = NonRepairableRBD(
        [("s", "e1"), ("e1", "e2"), ("e2", "t")], {"e1": engine, "e2": engine}
    )
    either = NonRepairableRBD(
        [("s", "e1"), ("s", "e2"), ("e1", "t"), ("e2", "t")],
        {"e1": engine, "e2": engine},
    )
    return PhasedMission(
        [
            ("take-off", 0.5 * scale, both),
            ("cruise", 20.0 * scale, either),
            ("landing", 0.5 * scale, both),
        ]
    )


def p(t):
    return np.exp(-RATE * np.asarray(t, dtype=float))


P0 = float(p(0.5))


def reliability(t: float) -> float:
    """UC-80's ``R(t)``, by hand."""
    if t < 0.5 or t >= 20.5:
        return float(p(t) ** 2)
    return float(2 * P0 * p(t) - p(t) ** 2)


def density(t: float) -> float:
    """UC-80's ``f(t)`` within the phases, by hand."""
    if t < 0.5 or t >= 20.5:
        return float(2 * RATE * p(t) ** 2)
    return float(2 * RATE * p(t) * (P0 - p(t)))


def test_the_reliability_over_time_is_the_use_case_s():
    mission = twin()
    got = mission.reliability_over_time([0.5, 20.5, 21.0])
    np.testing.assert_allclose(got, [0.995012, 0.814647, 0.810584], atol=5e-7)


@pytest.mark.parametrize("repaired", [False, True])
def test_a_time_a_rounding_before_a_phase_starts_is_at_its_start(repaired):
    # 0.1 h and 0.2 h of cruise are over at 0.30000000000000004 h, and the
    # landing needs both engines from then: asked for 0.3 h, the values are
    # those of the landing, as any value at an instant is the one just after.
    # (Engines whose repairs take a thousand million hours are not repaired.)
    pair = NonRepairableRBD(
        [("s", "e1"), ("s", "e2"), ("e1", "v"), ("e2", "v"), ("v", "t")],
        {"e1": ENGINE, "e2": ENGINE, "v": PerfectReliability},
    )
    slow = surv.Exponential.from_params([1e-9])
    mission = PhasedMission.from_diagram(
        pair,
        [
            MissionPhase("climb", 0.1),
            MissionPhase("cruise", 0.2),
            MissionPhase("landing", 1.0, k={"v": 2}),
        ],
        repairability={"e1": slow, "e2": slow} if repaired else None,
    )
    assert mission.phases[1].end > 0.3
    both = math.exp(-2 * RATE * 0.3)
    one = 2 * math.exp(-RATE * 0.3) - both
    assert mission.reliability_over_time(0.3) == pytest.approx(both, 1e-8)
    assert mission.df(0.3) == pytest.approx(2 * RATE * both, 1e-8)
    # Any earlier, it is the cruise's.
    before = 0.3 * (1 - 1e-12)
    assert mission.reliability_over_time(before) == pytest.approx(one, 1e-8)
    fails = 2 * RATE * (math.exp(-RATE * 0.3) - both)
    assert mission.df(before) == pytest.approx(fails, 1e-6)


def test_many_times_at_once_are_each_time_alone(monkeypatch):
    # The decision diagram is replayed for a phase's times together, in
    # parts where it is large, and neither changes a value: the phases'
    # starts and ends, which belong to the phase starting then, included.
    mission = twin(surv.Weibull.from_params([40.0, 1.7]))
    times = np.array([21.0, 0.0, 0.5, 3.25, 20.5, 20.499, 0.25, 11.0])
    over, density = mission.reliability_over_time(times), mission.df(times)
    alone = [mission.reliability_over_time(float(t)) for t in times]
    np.testing.assert_allclose(over, alone, rtol=1e-14)
    np.testing.assert_allclose(
        density, [mission.df(float(t)) for t in times], rtol=1e-14
    )
    assert over[0] == mission.reliability()
    monkeypatch.setattr(phased_mission, "_REPLAYED", 1)
    np.testing.assert_array_equal(mission.reliability_over_time(times), over)
    np.testing.assert_array_equal(mission.df(times), density)


def test_a_mission_rebuilt_keeps_its_decision_diagrams(monkeypatch):
    # A lever moves a life or a duration, not the structure, so the
    # phases' decision diagrams are made once however many are moved.
    made = []
    plans = PhasedMission._diagram_plans
    monkeypatch.setattr(
        PhasedMission,
        "_diagram_plans",
        lambda self: made.append(self) or plans(self),
    )
    mission = twin()
    sensitivity = mission.parameter_sensitivity()
    mission.tornado()
    assert made == [mission]
    # Rebuilt by hand, each with diagrams of its own.
    h = 1e-6
    up, down = (
        mission.with_levers({(None, "phase.cruise.duration"): 20.0 + way * h})
        for way in (1, -1)
    )
    slope = (up.reliability() - down.reliability()) / (2 * h)
    assert made == [mission, up, down]
    assert sensitivity[None]["phase.cruise.duration"] == pytest.approx(
        slope, rel=1e-6
    )


def test_a_mission_rebuilt_without_a_cause_has_diagrams_of_its_own():
    # A beta of 0 leaves no shared cause, a component fewer.
    unit = surv.Exponential.from_params([0.01])
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
    )

    def group(beta):
        return [CCFGroup(("a", "b"), BetaFactor(beta, basis="rate"))]

    mission = PhasedMission(
        [("out", 10.0, pair), ("back", 5.0, pair)], group(0.2)
    )
    mission.reliability()
    q = -np.expm1(-0.15)
    for beta, unreliability in ((0.0, q**2), (1.0, q)):
        made = mission._rebuilt(
            {**mission._init_args, "ccf_groups": group(beta)}
        )
        assert made.unreliability() == pytest.approx(unreliability, rel=1e-12)


@pytest.mark.parametrize("t", [0.0, 0.25, 0.5, 10.0, 20.0, 20.5, 20.75, 21.0])
def test_the_density_against_its_closed_form(t):
    # One-sided at a phase's ends, central inside: within 1e-5 of f
    # (its step is 1e-6 of t); at the cruise's start, where f is 0, a
    # one-sided step's error, h f' / 2, about 1e-11.
    assert twin().df(t) == pytest.approx(density(t), rel=1e-5, abs=1e-10)


def test_the_density_is_the_use_case_s():
    got = twin().df([0.0, 10.0, 20.0, 20.5])
    np.testing.assert_allclose(
        got, [0.01, 0.000440, 0.000838, 0.008146], atol=5e-7
    )


def test_the_density_and_the_steps_make_up_the_failures():
    # The density integrated over each phase, and the steps at the
    # phases' starts, add up to the mission's unreliability.
    mission = twin()
    within = sum(
        quad(lambda t: mission.df(t), a, b, epsabs=0, epsrel=1e-8)[0]
        for a, b in [(0.0, 0.5), (0.5, 20.5), (20.5, 21.0)]
    )
    step = 2 * P0 * p(20.5) - 2 * p(20.5) ** 2
    assert within + step == pytest.approx(mission.unreliability(), rel=1e-6)


def test_the_b_lives_are_the_use_case_s():
    mission = twin()
    b01 = -math.log(0.999) / (2 * RATE)
    b1 = -math.log(P0 - math.sqrt(P0**2 - 0.99)) / RATE
    got = mission.bx_life([0.1, 1.0, 10.0, 15.0])
    np.testing.assert_allclose(got, [b01, b1, 20.5, 20.5], rtol=1e-9)
    assert got[1] == pytest.approx(15.224159, abs=5e-7)
    # A target passed in the landing's step is its start, exactly.
    assert mission.bx_life(10.0) == 20.5


def test_a_b_life_past_what_the_mission_loses_is_refused():
    with pytest.raises(ValueError, match=r"18\.9416%"):
        twin().bx_life(20.0)
    with pytest.raises(ValueError, match="percentage"):
        twin().bx_life(100.0)


def test_the_mean_time_to_failure_is_the_use_case_s():
    mission = twin()
    pa, pb, pd = P0, float(p(20.5)), float(p(21.0))
    integral = (
        (1 - pa**2) / (2 * RATE)
        + 2 * pa * (pa - pb) / RATE
        - (pa**2 - pb**2) / (2 * RATE)
        + (pb**2 - pd**2) / (2 * RATE)
    )
    assert integral == pytest.approx(20.743725, abs=5e-7)
    expected = (integral - 21 * pd**2) / (1 - pd**2)
    assert mission.mean_time_to_failure() == pytest.approx(expected, rel=1e-9)
    assert expected == pytest.approx(19.647026, abs=5e-7)


@pytest.mark.parametrize("dead", [0.1, 0.3, 0.9])
def test_missions_that_fail_as_they_start_fail_at_0(dead):
    """Their mean time to failure came to -1e-16 or so, a difference of two
    numbers that round apart."""
    life = surv.Weibull.from_params([1e9, 3.0], f0=dead)
    line = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": life, "b": life}
    )
    for lengths in ((0.1, 0.2, 0.7), (0.3, 0.6, 5.1), (1.1, 2.2, 3.3)):
        mission = PhasedMission(
            [(f"p{i}", each, line) for i, each in enumerate(lengths)]
        )
        assert mission.mean_time_to_failure() == 0.0
        whole = sum(lengths) * (1.0 - dead) ** 2
        assert mission.expected_mission_time() == pytest.approx(whole)


def test_a_mission_that_cannot_fail_has_no_mean_time_to_failure():
    sure = NonRepairableRBD(
        [("s", "a"), ("a", "t")], {"a": PerfectReliability}
    )
    one = surv.Exponential.from_params([0.01])
    other = NonRepairableRBD([("s", "b"), ("b", "t")], {"b": one})
    mission = PhasedMission([("on", 0.0, other), ("off", 5.0, sure)])
    with pytest.raises(ValueError, match="cannot fail"):
        mission.mean_time_to_failure()


def test_the_tornado_is_the_use_case_s():
    result = twin().tornado()
    assert result.base_value == pytest.approx(math.exp(-0.21), rel=1e-12)
    rows = {(row.key, row.name): row for row in result.rows}
    cruise = rows[(None, "phase.cruise.duration")]
    assert (cruise.value_low, cruise.value_high) == pytest.approx(
        (math.exp(-0.19), math.exp(-0.23)), rel=1e-12
    )
    assert cruise.swing == pytest.approx(0.032426, abs=5e-7)
    for engine in ("e1", "e2"):
        row = rows[(engine, "failure_rate")]
        assert (row.value_low, row.value_high) == pytest.approx(
            (math.exp(-21 * 0.0095), math.exp(-21 * 0.0105)), rel=1e-12
        )
    landing = rows[(None, "phase.landing.duration")]
    assert landing.swing == pytest.approx(0.000811, abs=5e-7)
    assert result.rows[0] is cruise


def test_the_structural_importance_is_a_quarter():
    # Both engines must last to land: e1 is pivotal only where e2 never
    # fails, 1 of its 4 states.
    assert twin().structural_importance() == pytest.approx(
        {"e1": 0.25, "e2": 0.25}, rel=1e-12
    )


def test_one_phase_is_its_diagram():
    weibull = surv.Weibull.from_params([100.0, 2.0])
    exponential = surv.Exponential.from_params([0.004])
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {"a": weibull, "b": weibull, "c": exponential},
    )
    mission = PhasedMission([("only", 80.0, rbd)])
    t = np.array([5.0, 40.0, 80.0])
    np.testing.assert_allclose(mission.df(t), rbd.df(t), rtol=1e-5)
    assert mission.bx_life(10.0) == pytest.approx(rbd.bx_life(10.0), rel=1e-9)
    assert mission.structural_importance() == pytest.approx(
        rbd.structural_importance(), rel=1e-12
    )
    ours = {(r.key, r.name): r for r in mission.tornado().rows}
    theirs = {(r.key, r.name): r for r in rbd.tornado(80.0).rows}
    for key, row in theirs.items():
        assert (ours[key].value_low, ours[key].value_high) == pytest.approx(
            (row.value_low, row.value_high), rel=1e-9
        )


def standby_pair(model) -> PhasedMission:
    """One phase of 100 h: ``a`` operating, ``b`` cold on standby."""
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": model, "b": model, "v": PerfectReliability},
        k={"v": 1},
    )
    return PhasedMission.from_diagram(
        rbd, [MissionPhase("only", 100.0, blocks={"b": "standby"})]
    )


def test_a_cold_standby_pair_by_its_markov_chain():
    # R(t) = exp(-l t) (1 + l t), f(t) = l^2 t exp(-l t).
    rate = 0.01
    mission = standby_pair(surv.Exponential.from_params([rate]))
    t = np.array([10.0, 50.0, 99.0])
    np.testing.assert_allclose(
        mission.df(t), rate**2 * t * np.exp(-rate * t), rtol=1e-5
    )

    def sf(s):
        return math.exp(-rate * s) * (1 + rate * s)

    b10 = mission.bx_life(10.0)
    assert sf(b10) == pytest.approx(0.9, rel=1e-9)
    failed = quad(lambda s: 1 - sf(s), 0, 100, epsabs=0, epsrel=1e-12)[0]
    expected = 100 - failed / (1 - sf(100))
    assert mission.mean_time_to_failure() == pytest.approx(expected, rel=1e-8)
    with pytest.raises(NotImplementedError, match="structural importance"):
        mission.structural_importance()


def test_where_the_reliability_over_time_is_simulated_they_refuse():
    mission = standby_pair(surv.Weibull.from_params([100.0, 2.0]))
    routes = mission.analysis_routes()
    assert routes["reliability_over_time"].route == "simulated"
    for name, call in [
        ("df", lambda: mission.df(10.0)),
        ("bx_life", lambda: mission.bx_life(10.0)),
        ("mean_time_to_failure", mission.mean_time_to_failure),
        ("tornado", mission.tornado),
        ("structural_importance", mission.structural_importance),
    ]:
        assert routes[name].route == "refused"
        with pytest.raises(NotImplementedError) as error:
            call()
        assert str(error.value) == routes[name].reason


def test_a_common_cause_group_does_not_change_the_structural_importance():
    a = surv.Exponential.from_params([0.01])
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": a, "b": a}
    )
    series = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": a, "b": a}
    )
    phases = [("up", 1.0, series), ("on", 10.0, rbd)]
    plain = PhasedMission(phases).structural_importance()
    grouped = PhasedMission(
        phases,
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    ).structural_importance()
    assert grouped == pytest.approx(plain, rel=1e-12)
    assert plain == pytest.approx({"a": 2 / 3, "b": 2 / 3}, rel=1e-12)


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_they_scale_with_the_unit_of_time(scale):
    engine = surv.Exponential.from_params([RATE / scale])
    base, scaled = twin(), twin(engine, scale)
    assert scaled.bx_life(1.0) == pytest.approx(
        base.bx_life(1.0) * scale, rel=1e-9
    )
    assert scaled.df(10.0 * scale) == pytest.approx(
        base.df(10.0) / scale, rel=1e-6
    )
    assert scaled.mean_time_to_failure() == pytest.approx(
        base.mean_time_to_failure() * scale, rel=1e-9
    )


@pytest.mark.parametrize("rate", [1e-4, 1e-6])
def test_a_reliable_standby_pair_keeps_its_digits(rate):
    # Where little fails, 1 - R loses its digits: the chain's own flow
    # into its failed states and its integral keep them.
    mission = standby_pair(surv.Exponential.from_params([rate]))
    t = 50.0
    expected = rate**2 * t * math.exp(-rate * t)
    assert mission.df(t) == pytest.approx(expected, rel=1e-9)
    # E[T | T <= D] of a gamma(2) life, by its series in x = rate D:
    # D (2/3 - x/18 + O(x^2)), the first terms at these rates.
    d = 100.0
    x = rate * d
    expected = d * (2 / 3 - x / 18)
    assert mission.mean_time_to_failure() == pytest.approx(expected, rel=1e-6)


def guaranteed_then_unneeded(standby: bool) -> PhasedMission:
    """``d`` is needed in the first phase, where it is guaranteed, and
    not in the second, where it can fail: the mission never depends on
    it (with ``standby``, ``c`` stands by for ``b`` on the chain)."""
    unit = surv.Exponential.from_params([0.01])
    if standby:
        rbd = NonRepairableRBD(
            [("s", "b"), ("s", "c"), ("b", "v"), ("c", "v")]
            + [("v", "d"), ("d", "t")],
            {"b": unit, "c": unit, "v": PerfectReliability, "d": unit},
            k={"v": 1},
        )
        spare = {"c": "standby"}
    else:
        rbd = NonRepairableRBD(
            [("s", "a"), ("a", "d"), ("d", "t")], {"a": unit, "d": unit}
        )
        spare = {}
    return PhasedMission.from_diagram(
        rbd,
        [
            MissionPhase("g", 1.0, blocks={"d": "guaranteed", **spare}),
            MissionPhase("x", 5.0, blocks={"d": "not_needed", **spare}),
        ],
    )


@pytest.mark.parametrize("standby", [False, True])
def test_a_block_held_failed_fails_where_it_can(standby):
    mission = guaranteed_then_unneeded(standby)
    assert mission.birnbaum_importance()["d"] == 0.0
    assert mission.risk_achievement_worth()["d"] == pytest.approx(1.0)
    if not standby:
        assert mission.structural_importance() == {"a": 1.0, "d": 0.0}


def test_a_phase_of_no_duration_has_no_density():
    unit = surv.Exponential.from_params([0.01])
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    plain = PhasedMission([("p", 10.0, one), ("chk", 0.0, one)])
    pair = standby_pair(unit)
    chained = PhasedMission.from_diagram(
        pair._init_args["rbd"],
        [
            MissionPhase("p", 10.0, blocks={"b": "standby"}),
            MissionPhase("chk", 0.0, blocks={"b": "standby"}),
        ],
    )
    for mission in (plain, chained):
        assert mission.df(10.0) == 0.0
        assert mission.df(9.0) > 0.0


@pytest.mark.parametrize("rate", [1e-2, 1e-4, 1e-6])
def test_the_density_keeps_its_digits_late_in_a_mission(rate):
    # Three in series for 1 h, then any one of them for 10 h: R(t) =
    # p0^3 - (p0 - p)^3, f(t) = 3 (p0 - p)^2 rate p, small against F
    # late in the mission.
    unit = surv.Exponential.from_params([rate])
    nodes = {k: unit for k in "abc"}
    series = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")], nodes
    )
    parallel = NonRepairableRBD(
        [("s", k) for k in "abc"] + [(k, "t") for k in "abc"], nodes
    )
    mission = PhasedMission([("one", 1.0, series), ("two", 10.0, parallel)])
    t = 8.0
    gap = -math.expm1(-rate * (t - 1.0)) * math.exp(-rate)  # p0 - p
    expected = 3 * gap**2 * rate * math.exp(-rate * t)
    assert mission.df(t) == pytest.approx(expected, rel=1e-9)


def test_a_model_of_a_phase_s_own_has_its_density_from_the_phase_start():
    # Exponential(0.01) for 10 h, then Exponential(0.03): at 10 h the
    # density is the second phase's, 0.03 exp(-0.1).
    unit = surv.Exponential.from_params([0.01])
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    mission = PhasedMission.from_diagram(
        one,
        [
            MissionPhase("p", 10.0),
            MissionPhase(
                "q",
                10.0,
                blocks={
                    "a": BlockSetting(
                        model=surv.Exponential.from_params([0.03])
                    )
                },
            ),
        ],
    )
    got = mission.df([5.0, 10.0, 15.0])
    expected = [
        0.01 * math.exp(-0.05),
        0.03 * math.exp(-0.1),
        0.03 * math.exp(-0.25),
    ]
    np.testing.assert_allclose(got, expected, rtol=1e-9)


@pytest.mark.parametrize("kind", ["repaired", "on standby", "by phase"])
def test_a_value_as_a_phase_starts_is_the_one_just_after(kind):
    # Phases of 0.1 h and 0.2 h: in binary, 0.1 + 0.2 - 0.2 is not 0.1. Both
    # units are needed from 0.1 h on, and fail at 1 an hour each.
    unit = surv.Exponential.from_params([1.0])
    units = {"a": unit, "b": unit}
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], units
    )
    series = NonRepairableRBD([("s", "a"), ("a", "b"), ("b", "t")], units)
    rate = 2.0
    if kind == "repaired":
        # At 5 an hour each: the chance that both work, by hand.
        mission = PhasedMission(
            [("either", 0.1, pair), ("both", 0.2, series)],
            repairability=dict.fromkeys(
                "ab", surv.Exponential.from_params([5.0])
            ),
        )
        root = math.sqrt(14.0)
        works = (
            (2 + root) * math.exp(0.1 * (root - 4))
            - (2 - root) * math.exp(0.1 * (-root - 4))
        ) / (2 * root)
    elif kind == "on standby":
        mission = PhasedMission.from_diagram(
            NonRepairableRBD(
                [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
                {**units, "v": PerfectReliability},
                k={"v": 1},
            ),
            [
                MissionPhase("either", 0.1, blocks={"b": "standby"}),
                MissionPhase("both", 0.2, k={"v": 2}),
            ],
        )
        works = math.exp(-0.1)
    else:
        rate = 3.0
        faster = BlockSetting(model=surv.Exponential.from_params([rate]))
        mission = PhasedMission.from_diagram(
            NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit}),
            [
                MissionPhase("p", 0.1),
                MissionPhase("q", 0.2, blocks={"a": faster}),
            ],
        )
        works = math.exp(-0.1)
    assert mission.reliability_over_time(0.1) == pytest.approx(works, rel=1e-9)
    assert mission.df(0.1) == pytest.approx(rate * works, rel=1e-9)


def test_a_block_guaranteed_in_a_phase_adds_nothing_to_the_density_there():
    # In series, "a" cannot fail for 10 h: f(t) = 0.02 exp(-0.02 t), then
    # both can.
    lives = {
        "a": surv.Exponential.from_params([0.01]),
        "b": surv.Exponential.from_params([0.02]),
    }
    mission = PhasedMission.from_diagram(
        NonRepairableRBD([("s", "a"), ("a", "b"), ("b", "t")], lives),
        [
            MissionPhase("p", 10.0, blocks={"a": "guaranteed"}),
            MissionPhase("q", 10.0),
        ],
    )
    expected = [0.02 * math.exp(-0.1), 0.03 * math.exp(-0.35)]
    np.testing.assert_allclose(mission.df([5.0, 15.0]), expected, rtol=1e-9)
    shares = mission.barlow_proschan_importance()
    alone, both = -math.expm1(-0.2), math.exp(-0.2) * -math.expm1(-0.3)
    assert shares["a"] == pytest.approx(both / 3 / (alone + both), rel=1e-9)
