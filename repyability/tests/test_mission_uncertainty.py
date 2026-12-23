"""How sure a mission's values are, from the fits of its lives (UC-151 of the
maintenance README): the ranges over draws of the parameters, against closed
forms, a diagram's own ranges and missions built here from the lives of a
draw; and each input's share of the variance."""

import json

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv

from repyability import (
    BetaFactor,
    BlockSetting,
    CCFGroup,
    MissionPhase,
    NonRepairableRBD,
    PhasedMission,
    RegressionNode,
    Shocks,
)
from repyability.rbd import routes

E = surv.Exponential.from_params
W = surv.Weibull.from_params
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
LINE = [("s", "a"), ("a", "b"), ("b", "t")]
RANGES = (
    "sf_uncertainty",
    "phase_failure_probabilities_uncertainty",
    "bx_life_uncertainty",
    "mean_time_to_failure_uncertainty",
    "expected_mission_time_uncertainty",
)


class Known:
    """A parameter known to be ``value``: a distribution of one point, so
    that every draw is the mission with it."""

    def __init__(self, value):
        self.value = value

    def ppf(self, u):
        return np.full(np.shape(u), self.value)


def fitted(mean, n):
    """An exponential life fitted to ``n`` failures of mean ``mean``: its
    rate is ``1 / mean``, known to ``1 / sqrt(n)`` on the log scale."""
    lives = -np.log(1.0 - (np.arange(n) + 0.5) / n)
    return surv.Exponential.fit(mean * lives / lives.mean())


def one_unit(life, durations=(10.0, 10.0)):
    unit = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    return PhasedMission([(f"p{j}", d, unit) for j, d in enumerate(durations)])


# -- each draw is the mission with its lives ---------------------------


def by_phase(a=E([0.01]), b=W([80.0, 2.0])):
    """A diagram for each phase, the pair in the first and last."""
    pair = NonRepairableRBD(PAIR, {"a": a, "b": b})
    line = NonRepairableRBD(LINE, {"a": a, "b": b})
    return PhasedMission(
        [("out", 10.0, pair), ("work", 5.0, line), ("back", 10.0, pair)]
    )


def with_settings(a=W([80.0, 2.0]), b=W([80.0, 2.0]), start=E([0.05])):
    """One diagram, a phase giving a block a model of its own."""
    return PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": a, "b": b}),
        [
            MissionPhase(
                "start", 2.0, blocks={"a": BlockSetting(model=start)}
            ),
            MissionPhase("run", 20.0, blocks={"b": "guaranteed"}),
            MissionPhase("end", 3.0, k={}, blocks={"a": "not_needed"}),
        ],
    )


def mended(a=E([0.02]), b=E([0.03]), repair=E([0.4])):
    """A block repaired, the other on standby in the first phase."""
    return PhasedMission.from_diagram(
        NonRepairableRBD(PAIR, {"a": a, "b": b}),
        [
            MissionPhase("out", 20.0, blocks={"b": "standby"}),
            MissionPhase("back", 10.0),
        ],
        repairability={"a": repair},
    )


def grouped(life=W([60.0, 1.5]), beta=0.1):
    """Two blocks that share a cause of failure."""
    pair = NonRepairableRBD(PAIR, {"a": life, "b": life})
    line = NonRepairableRBD(LINE, {"a": life, "b": life})
    return PhasedMission(
        [("out", 10.0, pair), ("work", 5.0, line)],
        [CCFGroup(["a", "b"], BetaFactor(beta, basis="rate"))],
    )


def struck(p=0.5, rate=0.002):
    """Two blocks of different lives, and shocks that strike both."""
    pair = NonRepairableRBD(PAIR, {"a": E([0.01]), "b": W([60.0, 1.5])})
    return PhasedMission(
        [("out", 10.0, pair), ("back", 10.0, pair)],
        [CCFGroup(["a", "b"], Shocks(rate, p))],
    )


def on_demand(winch=W([150.0, 2.0]), starter=0.005):
    """Blocks worn by a phase's calls on them."""
    p = surv.FixedEventProbability.from_params(starter)
    boat = NonRepairableRBD(
        [("s", "starter"), ("starter", "winch"), ("winch", "t")],
        {"starter": p, "winch": winch},
    )
    return PhasedMission.from_diagram(
        boat,
        [
            MissionPhase("out", 2.0, demands={"starter": 1, "winch": 0}),
            MissionPhase("lift", 6.0, demands={"starter": 4, "winch": 10}),
        ],
    )


GROUP = grouped()
SHOCKS = struck()

#: A mission, how uncertain its models are said to be, each known to be
#: what one draw may make it, and the mission built with them.
DRAWN = {
    "a diagram a phase": (
        by_phase(),
        {
            "a": {"failure_rate": Known(0.02)},
            "b": {"alpha": Known(70.0), "beta": Known(1.4)},
        },
        by_phase(E([0.02]), W([70.0, 1.4])),
    ),
    "one population": (
        with_settings(),
        {("a", "b"): {"alpha": Known(50.0)}},
        with_settings(W([50.0, 2.0]), W([50.0, 2.0])),
    ),
    "a phase's own model": (
        with_settings(),
        {("a", "start"): {"failure_rate": Known(0.2)}},
        with_settings(start=E([0.2])),
    ),
    "a phase's own model and its block's": (
        with_settings(),
        {
            ("a", "start"): {"failure_rate": Known(0.2)},
            "a": {"beta": Known(1.2)},
        },
        with_settings(a=W([80.0, 1.2]), start=E([0.2])),
    ),
    "a repair, and a block on standby": (
        mended(),
        {
            "a": {"repairability": {"failure_rate": Known(0.1)}},
            "b": {"failure_rate": Known(0.08)},
        },
        mended(b=E([0.08]), repair=E([0.1])),
    ),
    "a life and its repair": (
        mended(),
        {
            "a": {
                "reliability": {"failure_rate": Known(0.05)},
                "repairability": [E([0.9])],
            }
        },
        mended(a=E([0.05]), repair=E([0.9])),
    ),
    "a common-cause group": (
        GROUP,
        {
            ("a", "b"): {"alpha": Known(40.0)},
            GROUP.ccf_groups[0]: {"beta": Known(0.4)},
        },
        grouped(W([40.0, 1.5]), 0.4),
    ),
    "shocks": (
        SHOCKS,
        {SHOCKS.ccf_groups[0]: {"rate": Known(0.01), "p": Known(0.9)}},
        struck(0.9, 0.01),
    ),
    "demands": (
        on_demand(),
        {"winch": {"alpha": Known(40.0)}, "starter": {"p": Known(0.02)}},
        on_demand(W([40.0, 2.0]), 0.02),
    ),
}


@pytest.mark.parametrize("kind", DRAWN)
def test_each_draw_is_the_mission_built_with_its_models(kind):
    mission, uncertainty, built = DRAWN[kind]
    before = mission.reliability()
    times = [1.0, 7.5, mission.duration]
    share = 50.0 * min(mission.unreliability(), built.unreliability())
    asked = (
        ("sf_uncertainty", (None,), lambda m: m.reliability()),
        (
            "sf_uncertainty",
            (times,),
            lambda m: m.reliability_over_time(times),
        ),
        ("bx_life_uncertainty", (share,), lambda m: m.bx_life(share)),
        (
            "bx_life_uncertainty",
            ([share, 1.5 * share],),
            lambda m: m.bx_life([share, 1.5 * share]),
        ),
        (
            "mean_time_to_failure_uncertainty",
            (),
            lambda m: m.mean_time_to_failure(),
        ),
        (
            "expected_mission_time_uncertainty",
            (),
            lambda m: m.expected_mission_time(),
        ),
    )
    for name, args, value in asked:
        found = getattr(mission, name)(*args, uncertainty, n_draws=2, seed=1)
        right = np.asarray(value(built))
        assert found.n_draws == 2 and found.band == "given"
        assert found.samples.shape == (2, *right.shape)
        np.testing.assert_allclose(found.samples, [right] * 2, rtol=1e-12)
        np.testing.assert_allclose(found.nominal, value(mission), rtol=1e-12)
        assert np.shape(found.nominal) == right.shape
    phases = mission.phase_failure_probabilities_uncertainty(
        uncertainty, n_draws=2, seed=1
    )
    right = built.phase_failure_probabilities()
    assert list(phases) == list(right)
    for name, found in phases.items():
        np.testing.assert_allclose(found.samples, [right[name]] * 2, 1e-12)
        assert found.nominal == mission.phase_failure_probabilities()[name]
        assert isinstance(found.nominal, float) and found.band == "given"
    # The mission given is as it was.
    assert mission.reliability() == before


def test_a_regression_block_at_each_phase_s_covariates():
    # A Weibull proportional-hazards life, by the load: with a list of
    # nodes, each draw is one of them, at every phase's own covariates.
    lives = np.array([50.0, 100.0, 150.0, 70.0, 12.5, 25.0, 37.5, 22.0])
    load = np.repeat([[1.0], [2.0]], 4, axis=0)
    fit = surv.WeibullPH.fit(lives, Z=load)

    def node(beta):
        return RegressionNode(fit.with_params([80.0, 1.5, beta]), [0.0])

    def mission(beta):
        return PhasedMission.from_diagram(
            NonRepairableRBD([("s", "a"), ("a", "t")], {"a": node(beta)}),
            [
                MissionPhase("idle", 5.0),
                MissionPhase(
                    "climb", 5.0, blocks={"a": BlockSetting(covariates=[1.0])}
                ),
            ],
        )

    def hazard(beta):
        return ((5.0 / 80.0) ** 1.5) + np.exp(beta) * (
            (10.0 / 80.0) ** 1.5 - (5.0 / 80.0) ** 1.5
        )

    given = mission(0.5)
    assert given.unreliability() == pytest.approx(-np.expm1(-hazard(0.5)))
    choice = {"a": [node(0.2), node(1.0)]}
    found = given.sf_uncertainty(uncertainty=choice, n_draws=30, seed=0)
    right = np.exp([-hazard(0.2), -hazard(1.0)])
    for value in found.samples:
        assert np.abs(right - value).min() < 1e-14
    assert len(np.unique(np.round(found.samples, 9))) == 2


# -- closed forms ------------------------------------------------------


def test_the_range_of_one_unit_is_its_rate_s():
    # Fitted to n failures, the log of the rate is normal about its
    # estimate with a standard deviation of 1 / sqrt(n), and every value
    # of a mission of one unit moves one way with it.
    mean, n, total = 100.0, 40, 20.0
    mission = one_unit(fitted(mean, n))
    levels = np.array([5.0, 50.0, 95.0])
    rates = np.exp(st.norm.ppf(levels / 100.0) / np.sqrt(n)) / mean
    options = {"n_draws": 512, "seed": 3, "sampling": "sobol"}

    def close(result, value, falls=False):
        right = value(rates[::-1] if falls else rates)
        found = result.percentile(levels)
        # A percentile of 512 even points is within one of them, which
        # moves the 5th by 1 / (512 * 0.103) standard deviations: 0.3% of
        # a rate known to 16%.
        np.testing.assert_allclose(found, right, rtol=4e-3)
        assert result.nominal == pytest.approx(value(1.0 / mean), rel=1e-9)
        assert result.band == "confidence" and result.undefined == 0

    sf = mission.sf_uncertainty(**options)
    close(sf, lambda r: np.exp(-r * total), falls=True)
    half = mission.sf_uncertainty(5.0, **options)
    close(half, lambda r: np.exp(-r * 5.0), falls=True)
    phases = mission.phase_failure_probabilities_uncertainty(**options)
    close(phases["p0"], lambda r: -np.expm1(-10.0 * r))
    close(
        phases["p1"], lambda r: np.exp(-10.0 * r) * -np.expm1(-10.0 * r)
    )  # rises with the rate while it is under ln(2) / 10
    b10 = mission.bx_life_uncertainty(5, **options)
    close(b10, lambda r: -np.log(0.95) / r, falls=True)
    time = mission.expected_mission_time_uncertainty(**options)
    close(time, lambda r: -np.expm1(-r * total) / r, falls=True)
    failing = mission.mean_time_to_failure_uncertainty(**options)
    close(
        failing,
        lambda r: 1.0 / r - total / np.expm1(r * total),
        falls=True,
    )


def test_the_draws_are_a_diagram_s():
    # One phase of a diagram is the diagram to its duration: the same
    # draws, for the same seed, and so the same range.
    a, b = fitted(100.0, 20), surv.Weibull.fit(
        W([60.0, 1.5]).qf(np.linspace(0.05, 0.95, 15))
    )
    pair = NonRepairableRBD(PAIR, {"a": a, "b": b})
    mission = PhasedMission([("run", 30.0, pair)])
    for sampling in ("random", "sobol"):
        options = {"n_draws": 50, "seed": 7, "sampling": sampling}
        ours = mission.sf_uncertainty([10.0, 30.0], **options)
        its = pair.sf_uncertainty([10.0, 30.0], **options)
        np.testing.assert_allclose(ours.samples, its.samples, rtol=1e-12)
        assert ours.band == its.band == "confidence"
        # A B-life, within the mission.
        times = mission.bx_life_uncertainty(5.0, **options).samples
        its = pair.bx_life_uncertainty(5.0, **options).samples
        its[its > 30.0] = np.inf
        assert 0 < np.isinf(its).sum() < 50
        np.testing.assert_allclose(times, its, rtol=1e-8)


def test_the_phases_draws_add_up_to_the_mission_s():
    lives = surv.Weibull.fit(W([60.0, 1.5]).qf(np.linspace(0.05, 0.95, 15)))
    mission = by_phase(fitted(100.0, 20), lives)
    options = {"n_draws": 40, "seed": 2}
    whole = mission.sf_uncertainty(**options)
    phases = mission.phase_failure_probabilities_uncertainty(**options)
    lost = np.sum([found.samples for found in phases.values()], axis=0)
    np.testing.assert_allclose(lost, 1.0 - whole.samples, rtol=1e-10)
    # At its last time, the reliability over time is the mission's.
    over = mission.sf_uncertainty([3.0, mission.duration], **options)
    np.testing.assert_allclose(over.samples[:, 1], whole.samples, rtol=1e-12)
    assert np.all(over.samples[:, 0] > over.samples[:, 1])


def test_blocks_of_one_fit_are_drawn_alike():
    # Two units of one fit in series are one for twice as long, draw by
    # draw; drawn apart, half the variance averages out.
    life = fitted(100.0, 25)
    line = NonRepairableRBD(LINE, {"a": life, "b": life})
    two = PhasedMission([("run", 10.0, line)])
    options = {"n_draws": 1024, "seed": 5, "sampling": "sobol"}
    alike = two.sf_uncertainty(**options)
    twice = one_unit(life, (20.0,)).sf_uncertainty(**options)
    np.testing.assert_allclose(alike.samples, twice.samples, rtol=1e-12)
    named = two.sf_uncertainty(uncertainty={("a", "b"): "fit"}, **options)
    np.testing.assert_allclose(named.samples, alike.samples, rtol=1e-12)
    apart = two.sf_uncertainty(uncertainty={"a": "fit", "b": "fit"}, **options)
    variance = np.expm1(1 / 25) * np.exp(1 / 25) / 100.0**2  # of a rate
    for found, times in ((alike, 4.0), (apart, 2.0)):
        spread = np.var(np.log(found.samples)) / 10.0**2
        assert spread == pytest.approx(times * variance, rel=0.03)


def test_draws_with_no_value_of_their_own():
    # A life that a draw starts past the mission's end cannot fail in it:
    # no mean time to failure (nan, left out), and a B-life never reached.
    late = surv.Weibull.from_params([50.0, 1.5], gamma=100.0)
    soon = surv.Weibull.from_params([50.0, 1.5], gamma=5.0)
    mission = one_unit(W([50.0, 1.5]))
    choice = {"a": [soon, late]}
    options = {"n_draws": 60, "seed": 0}
    mean = mission.mean_time_to_failure_uncertainty(choice, **options)
    never = np.isnan(mean.samples)
    assert 0 < never.sum() < 60 and mean.undefined == never.sum()
    right = one_unit(soon).mean_time_to_failure()
    np.testing.assert_allclose(mean.samples[~never], right, rtol=1e-9)
    assert mean.mean == pytest.approx(right)
    b5 = mission.bx_life_uncertainty(5, choice, **options)
    assert np.all(np.isinf(b5.samples) == never)
    reached = one_unit(soon).bx_life(5)
    np.testing.assert_allclose(b5.samples[~never], reached, rtol=1e-9)
    assert b5.percentile(99) == np.inf


def test_a_range_carries_the_lives_unit_and_goes_through_json():
    data = 100.0 * -np.log(1.0 - (np.arange(20) + 0.5) / 20)
    mission = one_unit(surv.Exponential.fit(data, unit="hours"))
    found = mission.sf_uncertainty([5.0, 20.0], n_draws=5, seed=0)
    assert found.model_unit == "hours"
    saved = json.loads(json.dumps(found.to_dict()))
    assert saved["samples"] == found.samples.tolist()
    phases = mission.phase_failure_probabilities_uncertainty(n_draws=5)
    assert {r.model_unit for r in phases.values()} == {"hours"}
    shares = mission.uncertainty_importance()
    assert shares.model_unit == "hours"


# -- whose uncertainty it is -------------------------------------------


def test_the_shares_of_a_line_in_closed_form():
    # ln R = -(r1 + r2) T, each log rate's variance 1 / n: a share of
    # r^2 / n over their sum, of the reliability and of a B-life alike.
    a, b = fitted(50.0, 10), fitted(200.0, 40)
    line = NonRepairableRBD(LINE, {"a": a, "b": b})
    mission = PhasedMission([("out", 5.0, line), ("back", 5.0, line)])
    parts = {"a": 0.02**2 / 10, "b": 0.005**2 / 40}
    total = sum(parts.values())
    for of, x in (("sf", None), ("sf", 3.0), ("bx_life", 5.0)):
        found = mission.uncertainty_importance(x, of=of)
        assert found.method == "delta" and found.first_order == found.total
        for node, part in parts.items():
            share = part / total
            assert found.first_order[node] == pytest.approx(share, rel=1e-5)
    # The variance: of R, (R T)^2 times that of the rates' sum.
    whole = mission.uncertainty_importance()
    r = mission.reliability()
    assert whole.variance == pytest.approx((10.0 * r) ** 2 * total, rel=1e-5)
    # The draws agree, about as far as so small a spread is linear.
    drawn = mission.uncertainty_importance(
        method="sobol", n_draws=1024, seed=1, sampling="sobol"
    )
    assert drawn.first_order["a"] == pytest.approx(
        parts["a"] / total, abs=0.02
    )
    assert drawn.total["b"] == pytest.approx(parts["b"] / total, abs=0.01)
    assert drawn.variance == pytest.approx(whole.variance, rel=0.3)


@pytest.mark.parametrize(
    "of", ["sf", "bx_life", "mean_time_to_failure", "expected_mission_time"]
)
def test_the_delta_method_against_missions_built_either_side(of):
    # Each uncertain parameter moved a little either way, the missions
    # built here: the variance is each derivative squared times the
    # parameter's variance.
    group = GROUP.ccf_groups[0]
    known = {
        "alpha": st.uniform(50.0, 20.0),
        "beta": st.uniform(1.4, 0.2),
    }
    share = st.uniform(0.05, 0.1)
    x = {"sf": None, "bx_life": 0.5}.get(of)

    def value(alpha=60.0, beta=1.5, ccf=0.1):
        m = grouped(W([alpha, beta]), ccf)
        if of == "sf":
            return m.unreliability()
        return m.bx_life(x) if of == "bx_life" else getattr(m, of)()

    def slope(**at):
        ((name, middle),) = at.items()
        step = 1e-4 * middle
        up, down = value(**{name: middle + step}), value(
            **{name: middle - step}
        )
        return (up - down) / (2.0 * step)

    lives = (
        slope(alpha=60.0) ** 2 * known["alpha"].var()
        + slope(beta=1.5) ** 2 * known["beta"].var()
    )
    causes = slope(ccf=0.1) ** 2 * share.var()
    found = GROUP.uncertainty_importance(
        x, {("a", "b"): known, group: {"beta": share}}, of=of
    )
    assert found.variance == pytest.approx(lives + causes, rel=1e-3)
    assert found.first_order["a", "b"] == pytest.approx(
        lives / (lives + causes), rel=1e-3
    )
    assert found.first_order[group] == pytest.approx(
        causes / (lives + causes), rel=1e-3
    )


def test_a_b_life_near_the_mission_s_end_is_differenced_on_one_side():
    # The unit's B-life is its hazard then over its rate, a moment before
    # the 20 h are up: at a rate a step lower the missions never reach it.
    unit, by = one_unit(fitted(100.0, 25)), 19.9999
    x = -100.0 * np.expm1(-by / 100.0)
    found = unit.uncertainty_importance(x, of="bx_life")
    assert found.variance == pytest.approx(by**2 / 25, rel=1e-3)


def test_a_b_life_on_a_phase_s_start_has_no_slope():
    # The line's phase loses the missions with either unit gone at its
    # start, 10 h: nearby lives leave it there, and lives further off not.
    assert GROUP.bx_life(3.0) == 10.0
    lives = {("a", "b"): {"alpha": st.uniform(20.0, 80.0)}}
    found = GROUP.uncertainty_importance(3.0, lives, of="bx_life")
    assert found.variance == 0.0 and np.isnan(found.first_order["a", "b"])
    drawn = GROUP.uncertainty_importance(
        3.0, lives, of="bx_life", method="sobol", n_draws=64, seed=0
    )
    assert drawn.variance > 0.1


def test_a_repair_s_share_beside_its_block_s():
    # The mission of a cold pair with one repaired: the shares are the
    # chain's slopes in the life's rate and the repair's, by hand.
    life, repair = fitted(50.0, 20), fitted(2.5, 8)
    mission = mended(a=life, repair=repair)
    found = mission.uncertainty_importance()
    assert list(found.first_order) == ["a"]
    apart = mission.uncertainty_importance(
        uncertainty={
            "a": {"reliability": "fit"},
            ("a",): {"repairability": "fit"},
        }
    )

    def lost(rate=0.02, mending=0.4):
        return mended(a=E([rate]), repair=E([mending])).unreliability()

    h = 1e-4
    by_life = (lost(0.02 * (1 + h)) - lost(0.02 * (1 - h))) / (2 * h)
    by_repair = (lost(mending=0.4 * (1 + h)) - lost(mending=0.4 * (1 - h))) / (
        2 * h
    )
    parts = by_life**2 / 20, by_repair**2 / 8
    assert found.variance == pytest.approx(sum(parts), rel=1e-4)
    assert apart.variance == pytest.approx(sum(parts), rel=1e-4)
    assert apart.first_order["a"] == pytest.approx(
        parts[0] / sum(parts), rel=1e-4
    )


def test_a_phase_s_own_model_is_shared_out_by_sobol_s_indices():
    # b is guaranteed after the start-up of 2 h, so the mission fails where
    # b fails in it and a in the 22 h it is needed: with a probability of
    # F_b(2) (1 - exp(-X - Y)), X = 2 r1 of the start-up's rate and Y =
    # 20 r2 of a's own, each lognormal.
    mission = with_settings(
        a=fitted(80.0, 60), b=E([0.02]), start=fitted(20.0, 5)
    )
    with pytest.raises(ValueError, match=r"\('a', 'start'\).*sobol"):
        mission.uncertainty_importance()
    drawn = mission.uncertainty_importance(
        method="sobol", n_draws=1024, seed=0, sampling="sobol"
    )
    assert set(drawn.first_order) == {"a", ("a", "start")}
    z, weights = np.polynomial.hermite_e.hermegauss(60)
    weights = weights / weights.sum()
    # The mean and variance of exp(-X) and of exp(-Y).
    (mean_x, var_x), (mean_y, var_y) = (
        (weights @ left, weights @ left**2 - (weights @ left) ** 2)
        for left in (
            np.exp(-2.0 / 20.0 * np.exp(z / np.sqrt(5))),
            np.exp(-20.0 / 80.0 * np.exp(z / np.sqrt(60))),
        )
    )
    variance = var_x * var_y + var_x * mean_y**2 + var_y * mean_x**2
    failing = -np.expm1(-0.02 * 2.0)
    assert drawn.variance == pytest.approx(failing**2 * variance, rel=0.05)
    first = drawn.first_order
    assert first["a"] == pytest.approx(var_y * mean_x**2 / variance, abs=0.02)
    assert first["a", "start"] == pytest.approx(
        var_x * mean_y**2 / variance, abs=0.02
    )


# -- refusals ----------------------------------------------------------


def ask(mission, name, **options):
    args = (5,) if name == "bx_life_uncertainty" else ()
    return getattr(mission, name)(*args, **options)


@pytest.mark.parametrize("name", [*RANGES, "uncertainty_importance"])
def test_a_simulated_mission_s_ranges_are_refused_with_the_way_round(name):
    lives = surv.Weibull.fit(W([60.0, 1.5]).qf(np.linspace(0.05, 0.95, 15)))
    mission = mended(a=lives)
    with pytest.raises(NotImplementedError) as refusal:
        ask(mission, name)
    message = str(refusal.value)
    assert "block 'a'" in message and "draw the lives yourself" in message
    assert "method='simulate'" in message
    route = mission.analysis_routes()[name]
    assert route.route == "refused" and route.reason == message


@pytest.mark.parametrize("name", RANGES)
def test_a_mission_with_no_fit_says_what_to_give(name):
    mission = by_phase()
    with pytest.raises(routes.Refused, match="give the uncertain nodes"):
        ask(mission, name)
    route = mission.analysis_routes()[name]
    assert route.route == "simulated"
    assert "Given no uncertainty, it refuses" in route.reason


def test_what_is_wrong_with_what_is_given_is_said():
    mission = by_phase(fitted(100.0, 10))
    for error, match, call in (
        (
            ValueError,
            "'x' in uncertainty is not a component",
            lambda: mission.sf_uncertainty(uncertainty={"x": "fit"}),
        ),
        (
            ValueError,
            "from 0 to the mission's duration",
            lambda: mission.sf_uncertainty(26.0),
        ),
        (ValueError, "n_draws", lambda: mission.sf_uncertainty(n_draws=0)),
        (
            ValueError,
            "sampling",
            lambda: mission.sf_uncertainty(sampling="latin"),
        ),
        (
            TypeError,
            "n_draws",
            lambda: mission.sf_uncertainty(mc_samples=100),
        ),
        (
            ValueError,
            "x is required",
            lambda: mission.bx_life_uncertainty(None),
        ),
        (
            ValueError,
            "x must be a percentage",
            lambda: mission.bx_life_uncertainty(100.0),
        ),
        (
            ValueError,
            "share of missions that fail",
            lambda: mission.bx_life_uncertainty(99.0),
        ),
        (
            ValueError,
            "of must be",
            lambda: mission.uncertainty_importance(of="mean"),
        ),
        (
            ValueError,
            "method must be",
            lambda: mission.uncertainty_importance(method="random"),
        ),
        (
            ValueError,
            "x is not taken for of='expected_mission_time'",
            lambda: mission.uncertainty_importance(
                5.0, of="expected_mission_time"
            ),
        ),
        (
            ValueError,
            "of='bx_life' needs",
            lambda: mission.uncertainty_importance(of="bx_life"),
        ),
        (
            ValueError,
            "rel_step",
            lambda: mission.uncertainty_importance(rel_step=0.0),
        ),
    ):
        with pytest.raises(error, match=match):
            call()
    with pytest.raises(ValueError, match="one tuple of nodes"):
        GROUP.sf_uncertainty(uncertainty={"a": {"alpha": Known(50.0)}})


def test_a_share_of_what_some_draws_do_not_have_is_refused():
    mission = one_unit(fitted(100.0, 4))
    most = 100.0 * mission.unreliability() * 0.98
    assert np.isfinite(
        mission.uncertainty_importance(most, of="bx_life").variance
    )
    with pytest.raises(ValueError, match=r"In \d+ of 64 draws .* no bx_life"):
        mission.uncertainty_importance(
            most, of="bx_life", method="sobol", n_draws=64, seed=0
        )


def test_a_block_named_as_another_s_model_in_a_phase_is_refused():
    pair = NonRepairableRBD(
        [("s", "a"), ("s", ("a", "start")), ("a", "t"), (("a", "start"), "t")],
        {"a": fitted(100.0, 10), ("a", "start"): E([0.01])},
    )
    mission = PhasedMission.from_diagram(
        pair,
        [MissionPhase("start", 5.0, blocks={"a": BlockSetting(model=E([1]))})],
    )
    with pytest.raises(routes.Refused, match="rename that block"):
        mission.sf_uncertainty()
    assert mission.analysis_routes()["sf_uncertainty"].route == "refused"
