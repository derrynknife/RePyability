"""A model changed in place after it was given to a diagram.

A new diagram gives the answers of its models as they are when it is built,
and one already built goes on giving those of the models it was built with,
whatever has been asked of either before. Each answer is held to that of the
same diagram built around new models of the same values.
"""

import copy
import gc
import inspect
import json
import pickle
import subprocess
import sys
import threading
import weakref

import numpy as np
import pytest
import surpyval as surv
from scipy import stats

import repyability
import repyability.schedule
import repyability.value
from repyability import (
    BetaFactor,
    Campaign,
    CCFGroup,
    DegradingNode,
    EventTree,
    FaultTree,
    Leg,
    LoadSharingModel,
    MissionProgramme,
    Network,
    NonRepairable,
    NonRepairableRBD,
    PhasedMission,
    RegressionNode,
    Repairable,
    RepairableRBD,
    RepeatedNode,
    RepeatedStandbyNode,
    SafetyChannel,
    SafetyFunction,
    StandbyModel,
    failure_finding,
    scheduled_replacement,
    stress_strength,
)
from repyability.maintenance import AgePolicy, UnitPlan
from repyability.rbd.results import _ResultMapping
from repyability.schedule import (
    Condition,
    DutyPlan,
    Shifts,
    failures_by_period,
)
from repyability.tests import catalogue
from repyability.utils.own_models import _KEPT, own, owned

E = surv.Exponential.from_params
W = surv.Weibull.from_params
L = surv.LogNormal.from_params
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
ONE = [("s", "a"), ("a", "t")]
TIMES = np.array([5.0, 40.0, 90.0])


def numbers(value):
    """Every number of a result, in order."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return np.concatenate([numbers(v) for v in value] or [np.zeros(0)])
    return np.ravel(np.asarray(value, dtype=float))


def same(a, b):
    a, b = numbers(a), numbers(b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def follows(make, change, build, ask):
    """Check ``ask(build(model))`` as the model that ``make()`` gives is
    changed by ``change``."""
    model, changed = make(), make()
    change(changed)
    right = ask(build(changed))
    old = build(model)
    before = ask(old)
    untouched = build(model)
    change(model)
    assert not same(before, right)  # (the change does change the answer)
    assert same(ask(build(model)), right)
    assert same(ask(old), before)
    # (One that had not been asked anything yet.)
    assert same(ask(untouched), before)


def test_a_pair_asked_before_and_after():
    def build(life):
        pump = {"reliability": life, "repairability": E([0.1])}
        return RepairableRBD(PAIR, {"a": pump, "b": pump})

    def ask(rbd):
        return rbd.mean_availability(), rbd.mean_time_to_first_failure()

    life = E([0.01])
    old = build(life)
    assert ask(old) == pytest.approx((1 - (1 / 11) ** 2, 650.0))
    life.params = np.array([0.02])
    assert ask(build(life)) == pytest.approx((1 - (1 / 6) ** 2, 200.0))
    assert ask(old) == pytest.approx((1 - (1 / 11) ** 2, 650.0))
    # A write into the array too.
    life.params[0] = 0.01
    assert ask(build(life)) == pytest.approx((1 - (1 / 11) ** 2, 650.0))


# -- Models of every kind --------------------------------------------------


class Mine:
    """A user's own life, of a constant rate."""

    def __init__(self, rate):
        self.rate = rate

    def sf(self, x):
        return np.exp(-self.rate * np.asarray(x, dtype=float))

    def ff(self, x):
        return -np.expm1(-self.rate * np.asarray(x, dtype=float))


def scaled(*path, by=1.25):
    """A change of the attribute at ``path``: an array written into, or a
    number put in its place."""

    def change(model):
        for name in path[:-1]:
            model = getattr(model, name)
        value = getattr(model, path[-1])
        if isinstance(value, np.ndarray):
            value[...] = value * by
        else:
            setattr(model, path[-1], value * by)

    return change


def replaced(model):
    model.params = np.array(model.params) * [1.25, 1.0]


def mixture():
    return surv.MixtureModel.from_params(
        surv.Weibull, [[10.0, 2.0], [100.0, 3.0]], [0.4, 0.6]
    )


def swapped_weights(model):
    model.w[:] = model.w[::-1].copy()


KINDS = {
    "a parameter": (lambda: W([100.0, 2.0]), replaced),
    "its array": (lambda: W([100.0, 2.0]), scaled("params")),
    "its offset": (lambda: W([100.0, 2.0], gamma=5.0), scaled("gamma")),
    "a share that never fails": (
        lambda: W([100.0, 2.0], lfp_p=0.7),
        scaled("lfp_p"),
    ),
    "a share dead on arrival": (
        lambda: W([100.0, 2.0], f0=0.1),
        scaled("f0"),
    ),
    "its hazard ratio": (lambda: W([100.0, 2.0], hr=2.0), scaled("hr")),
    "one that may end before 0": (
        lambda: W([100.0, 2.0], gamma=-5.0),
        scaled("params"),
    ),
    "a fit": (catalogue.fitted_life, scaled("params")),
    "a mixture": (mixture, scaled("params")),
    "a mixture's weights": (mixture, swapped_weights),
    "a Bayesian fit": (catalogue.bayes_life, scaled("posterior", "points")),
    "a spline": (catalogue.royston_parmar_life, scaled("params", by=1.02)),
    "a regression at a unit's covariates": (
        catalogue.life_at_load,
        scaled("regression", "params"),
    ),
    "the covariates": (catalogue.life_at_load, scaled("Z")),
    "a life at a usage rate": (catalogue.usage_life, scaled("rate")),
    "a degradation process": (catalogue.wear, scaled("threshold")),
    "a user's own class": (lambda: Mine(0.01), scaled("rate")),
}


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_model(kind):
    fitted, change = KINDS[kind]
    # (The catalogue's fits are each fitted once: not to be changed.)
    first = fitted()

    follows(
        lambda: copy.deepcopy(first),
        change,
        lambda life: NonRepairableRBD(ONE, {"a": life}),
        lambda rbd: (rbd.sf(TIMES * 4), rbd.mean()),
    )


REPAIRED = [kind for kind in KINDS if kind != "a user's own class"]


@pytest.mark.parametrize("kind", REPAIRED)
def test_every_kind_of_life_repaired(kind):
    fitted, change = KINDS[kind]
    first = fitted()

    follows(
        lambda: copy.deepcopy(first),
        change,
        lambda life: RepairableRBD(
            ONE, {"a": {"reliability": life, "repairability": L([1.0, 0.5])}}
        ),
        lambda rbd: (rbd.mean_availability(), rbd.point_availability(TIMES)),
    )


def test_a_model_asked_for_its_mean_before_it_changed():
    # (Until 0.37 surpyval kept the first answer, SurPyval #2404.)
    life = W([100.0, 2.0])
    life.mean()
    life.params = np.array([50.0, 2.0])
    assert NonRepairable(life).reliability.mean() == W([50.0, 2.0]).mean()


# -- Everything that takes models ------------------------------------------


def spec(life):
    return {"reliability": life, "repairability": E([0.5])}


def fault_tree(life):
    return FaultTree({"top": ("and", ["a", "b"])}, {"a": life, "b": life})


def mission(life):
    diagram = NonRepairableRBD(PAIR, {"a": life, "b": E([0.01])})
    return PhasedMission([("out", 10.0, diagram), ("back", 5.0, diagram)])


def upgraded(life):
    return RepairableRBD(
        ONE,
        {
            "a": {
                **spec(W([80.0, 2.0])),
                "upgrade": {"at": 30.0, "reliability": life},
            }
        },
    )


def replaced_in(duration):
    task = {"policy": "age", "interval": 60.0, "duration": duration}
    return RepairableRBD(
        ONE, {"a": {**spec(W([80.0, 2.0])), "preventive": task}}
    )


def delayed(delay):
    return RepairableRBD(
        ONE, {"a": {**spec(E([0.01])), "repair_delay": delay}}
    )


def standby(life, factor):
    pair = {"units": 2, "k": 1, "dormancy_factor": factor}
    return RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": life,
                "repairability": L([1.0, 0.5]),
                "standby": pair,
            }
        },
    )


def with_tests(duration):
    test = {"interval": 50.0, "duration": duration}
    return RepairableRBD(ONE, {"a": {**spec(E([0.01])), "inspection": test}})


def in_the_long_run(rbd):
    return rbd.mean_availability(), rbd.point_availability(TIMES)


def reliability(system):
    return system.sf(TIMES)


#: Each: how it is built around a Weibull, and what it is asked.
TAKERS = {
    "a non-repairable diagram": (
        lambda life: NonRepairableRBD(PAIR, {"a": life, "b": life}),
        lambda rbd: (rbd.sf(TIMES), rbd.mean(), rbd.random(3, seed=1)),
    ),
    "common causes": (
        lambda life: NonRepairableRBD(
            PAIR,
            {"a": life, "b": life},
            ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
        ),
        reliability,
    ),
    "a repairable diagram": (
        lambda life: RepairableRBD(PAIR, {"a": spec(life), "b": spec(life)}),
        lambda rbd: (
            in_the_long_run(rbd),
            rbd.expected_events(50.0).system_failures,
            rbd.availability(50.0, mc_samples=20, seed=1).availability,
        ),
    ),
    "a repair time": (
        lambda time: RepairableRBD(
            ONE, {"a": {"reliability": E([0.01]), "repairability": time}}
        ),
        in_the_long_run,
    ),
    "a diagram within another": (
        lambda life: RepairableRBD(
            ONE, {"a": RepairableRBD(ONE, {"a": spec(life)})}
        ),
        in_the_long_run,
    ),
    "a diagram as a life": (
        lambda life: RepairableRBD(
            ONE,
            {"a": spec(NonRepairableRBD(PAIR, {"a": life, "b": life}))},
        ),
        in_the_long_run,
    ),
    "an upgrade": (upgraded, lambda rbd: rbd.point_availability(TIMES)),
    "a replacement's time": (replaced_in, in_the_long_run),
    "a repair's delay": (delayed, in_the_long_run),
    "a cold standby pair": (lambda life: standby(life, 0.0), in_the_long_run),
    "a warm standby pair": (
        lambda life: standby(life, 0.3),
        lambda rbd: rbd.mean_availability(),
    ),
    "a test's time": (with_tests, in_the_long_run),
    "a fault tree": (
        fault_tree,
        lambda tree: tree.top_event_probability(TIMES),
    ),
    "a repaired fault tree": (
        lambda life: fault_tree(spec(life)),
        lambda tree: tree.mean_unavailability(),
    ),
    "an event tree": (
        lambda life: EventTree(
            0.1,
            {"a": fault_tree(life)},
            {("success",): "ok", ("failure",): "bad"},
        ),
        lambda tree: tree.sequence_frequencies(TIMES).frequencies,
    ),
    "a network": (
        lambda life: Network(
            {"a": ("s", "t", life), "b": ("s", "t", life)}, "s", "t"
        ),
        reliability,
    ),
    "a mission": (mission, lambda flown: flown.reliability()),
    "a campaign": (
        lambda life: Campaign(
            [Leg("one", mission(life), count=3)], {"A": {"a": 0.0, "b": 0.0}}
        ),
        lambda campaign: campaign.completion().leg,
    ),
    "a programme": (
        lambda life: MissionProgramme(mission(life), 2, 1, per=24.0),
        lambda programme: programme.simulate(
            100.0, mc_samples=20, seed=1
        ).completed,
    ),
    "a safety function": (
        lambda life: SafetyFunction(
            dict.fromkeys(
                "ab",
                SafetyChannel(
                    dangerous_undetected=life,
                    proof_test_interval=50.0,
                    repair=8.0,
                ),
            ),
            1,
        ),
        lambda function: function.pfd_avg(),
    ),
    "a part": (
        lambda life: NonRepairable(
            life, L([1.0, 0.5]), planned_cost=1.0, unplanned_cost=9.0
        ),
        lambda part: (
            part.mean_availability(),
            part.find_optimal_replacement(),
        ),
    ),
    "a unit's plan": (
        lambda life: UnitPlan(life, L([1.0, 0.5]), [AgePolicy(60.0)]),
        lambda plan: plan.diagram().mean_availability(),
    ),
    "a standby arrangement": (
        lambda life: StandbyModel([life, life]),
        lambda model: (model.sf(TIMES), model.mean()),
    ),
    "units repeated": (
        lambda life: RepeatedNode(life, 3, "parallel"),
        reliability,
    ),
    "spares repeated": (
        lambda life: RepeatedStandbyNode(life, 3),
        reliability,
    ),
    "a degrading part": (
        lambda life: DegradingNode([(1.0, life), (0.5, life)]),
        reliability,
    ),
    "a part's own decisions": (
        lambda life: life,
        lambda life: (
            scheduled_replacement(
                NonRepairable(life, planned_cost=1.0, unplanned_cost=9.0), 60.0
            ).cost_rate,
            failure_finding(NonRepairable(life), 50.0).mean_unavailability,
        ),
    ),
    "a strength": (
        lambda strength: strength,
        lambda strength: stress_strength(strength, W([50.0, 2.0])).reliability,
    ),
    "a forecast": (
        lambda life: life,
        lambda life: failures_by_period(
            NonRepairable(life),
            DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
                "2026-01-01", "2026-04-01"
            ),
            "month",
            unit="hours",
        ).expected_failures,
    ),
}

#: Functions, which hold nothing: there is no diagram built before.
FUNCTIONS = {"a part's own decisions", "a strength", "a forecast"}


@pytest.mark.parametrize("taker", TAKERS)
def test_everything_that_takes_a_model(taker):
    build, ask = TAKERS[taker]

    def make():
        # (A test is over well within its interval.)
        return L([0.8, 0.3]) if taker == "a test's time" else W([90.0, 2.0])

    if taker not in FUNCTIONS:
        follows(make, replaced, build, ask)
        return
    model, changed = make(), make()
    replaced(changed)
    before = ask(model)
    replaced(model)
    assert not same(ask(model), before) and same(ask(model), ask(changed))


def test_a_regression_shared_by_a_load_and_at_covariates():
    first = catalogue.aft()

    for build in (
        lambda model: LoadSharingModel([model] * 2, load=2.0),
        lambda model: RegressionNode(model, covariates=[1.5]),
    ):
        follows(
            lambda: copy.deepcopy(first), scaled("params"), build, reliability
        )


def test_an_overhauled_unit():
    first = catalogue.crow_amsaa()

    def build(process):
        unit = Repairable(process)
        unit.set_repair_and_overhaul_costs(1.0, 20.0)
        return unit

    follows(
        lambda: copy.deepcopy(first),
        scaled("params"),
        build,
        lambda unit: unit.find_optimal_overhaul_interval(),
    )


def test_a_part_put_off_too_long():
    # A life in the public classes of the schedule's tasks.
    follows(
        lambda: W([90.0, 2.0]),
        replaced,
        lambda life: Condition(life, fresh=(1.0,), stale=(1.5,), lasts=30.0),
        lambda condition: condition.life.sf(TIMES),
    )


#: What is public and takes no model: a new class or function is either
#: here or decorated with ``owns_models``.
TAKE_NO_MODEL = {
    # (Its subclasses take them.)
    "RBD",
    # Lives and systems given by numbers.
    "MarkovComponent",
    "MarkovModel",
    "PerfectReliability",
    "PerfectUnreliability",
    "BetaFactor",
    "MGL",
    "AlphaFactor",
    "CCFGroup",
    "Shocks",
    "shock_nodes",
    "FunctionalDependency",
    "Cascade",
    "minimal_repair_time_to_nth_failure",
    "error_factor",
    # Dates, times and prices.
    "Opportunity",
    "Opportunities",
    "InspectionRounds",
    "Timeline",
    "Timelines",
    "DemandSchedule",
    "ValueSchedule",
    "AvailabilityContract",
    "CalendarContext",
    "Continuous",
    "DutyPlan",
    "Rate",
    "Readings",
    "Roster",
    "Runs",
    "Shifts",
    "Usage",
    "UsageForecast",
    "Recurrence",
    "Season",
    "Task",
    "Package",
    "PackageTask",
    "Strategy",
    "HazardRatio",
    "shutdown_spec",
    "work_by_period",
    "sil_band",
    "architectural_sil",
    # Diagrams, parts and tasks, which hold copies already.
    "events_by_period",
    "best_packages",
    "total_cost_by_window",
    "optimal_layered_visits",
    "layered_cost_rate",
    "run_shard",
    # Results, documents and seeds.
    "AnalysisRoute",
    "AnalysisRoutes",
    "RankedCutSet",
    "SimulationChunk",
    "value_plan",
    "npv_schema",
    "seed_entropy",
    "warm_up",
    # They read the model given, and keep nothing.
    "model_parameters",
    "covariate_count",
}


def public():
    """Every public class and function by name, but results and warnings."""
    for module in (repyability, repyability.schedule, repyability.value):
        for name in module.__all__:
            value = getattr(module, name)
            if callable(value) and not (
                inspect.isclass(value)
                and issubclass(value, (_ResultMapping, Warning))
            ):
                yield name, value


def test_everything_public_that_takes_models_has_copies_of_them():
    without = {
        name for name, value in public() if not vars(value).get("_owns_models")
    }
    assert without == TAKE_NO_MODEL


# -- Every repairable diagram of the catalogue -----------------------------


def given_anew(value, made):
    """``value``, a diagram's arguments, with a new model for each
    parametric model or mixture in it: ``made``, by the old one's id."""
    if type(value) is dict:
        return {k: given_anew(v, made) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(given_anew(v, made) for v in value)
    if isinstance(value, (surv.Parametric, surv.MixtureModel)):
        if id(value) not in made:
            made[id(value)] = copy.deepcopy(value)
        return made[id(value)]
    return value


def longer(model):
    """Change a model in place: its times a quarter longer (or shorter, by
    its first parameter), or half as probable."""
    params = np.array(model.params, dtype=float)
    if isinstance(model, surv.MixtureModel):
        params[:, 0] *= 1.25
    elif model.dist.name in ("FixedEventProbability", "Bernoulli"):
        params *= 0.5
    else:
        params[0] *= 1.25
    model.params = params


#: Diagrams that say why they refuse a life changed under them: what they
#: are given beside it was worked out from it.
WORKED_OUT_FOR_ANOTHER = {
    "replaced on a calendar policy",
    "calendar policy in a maintenance group",
    "fitted ARA process",
}


def answers(rbd):
    out = []
    for ask in (
        lambda: rbd.mean_availability(),
        lambda: rbd.point_availability([0.7, 5.0, 40.0]),
    ):
        try:
            out.append(numbers(ask()))
        except (NotImplementedError, ValueError) as refused:
            out.append(str(refused))
    return out


def as_right(a, b):
    return all(
        x == y if isinstance(x, str) else same(x, y) for x, y in zip(a, b)
    )


@pytest.mark.parametrize("kind", list(catalogue.repairable_kinds()))
def test_every_repairable_diagram(kind):
    rbd = catalogue.repairable_kinds()[kind]
    made: dict = {}
    given = given_anew(rbd._init_args, made)
    old = type(rbd)(**given)
    before = answers(old)
    for model in made.values():
        longer(model)
    if kind in WORKED_OUT_FOR_ANOTHER:
        with pytest.raises(ValueError, match="Component 'a': its "):
            type(rbd)(**given)
    else:
        right = answers(type(rbd)(**given_anew(given, {})))
        assert as_right(answers(type(rbd)(**given)), right)
    assert as_right(answers(old), before)


# -- What stays shared -----------------------------------------------------


def test_nodes_given_one_model_share_one():
    life, repair = W([100.0, 2.0]), E([0.1])
    pump = {"reliability": life, "repairability": repair}
    rbd = RepairableRBD(PAIR, {"a": pump, "b": dict(pump)})
    a, b = rbd.components["a"], rbd.components["b"]
    assert a.reliability is b.reliability is not life
    assert a.time_to_replace is b.time_to_replace
    # And so do two diagrams, until it changes.
    again = NonRepairableRBD(ONE, {"a": life})
    assert again.reliabilities["a"] is a.reliability
    life.params = np.array([50.0, 2.0])
    assert NonRepairableRBD(ONE, {"a": life}).reliabilities["a"] is not (
        a.reliability
    )
    assert a.reliability.params[0] == 100.0


def test_units_of_one_regression_share_it():
    model = copy.deepcopy(catalogue.aft())
    a, b = (RegressionNode(model, covariates=[z]) for z in (1.0, 2.0))
    assert a.model is b.model is not model
    at = [model.at([z]) for z in (1.0, 2.0)]
    assert own(at[0]).regression is own(at[1]).regression is a.model


def test_a_rebuilt_diagram_has_the_very_same_models():
    life = W([100.0, 2.0], gamma=-3.0)
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                **spec(life),
                "preventive": {"policy": "age", "interval": 60.0},
            }
        },
    )
    again = rbd.with_intervals({"a": 50.0})
    assert again.components["a"].reliability is rbd.components["a"].reliability
    assert own(rbd.components["a"].reliability) is (
        rbd.components["a"].reliability
    )


def test_one_fit_at_two_nodes_is_drawn_once():
    fit = copy.deepcopy(catalogue.fitted_life())

    def spread(models):
        rbd = NonRepairableRBD(
            [("s", "a"), ("a", "b"), ("b", "t")], dict(zip("ab", models))
        )
        return np.ptp(rbd.sf_uncertainty(60.0, n_draws=200, seed=1).samples)

    # (Two fits, drawn apart, average out a little.)
    assert spread([fit, fit]) > spread([fit, copy.deepcopy(fit)])


#: Lives for a fit, 15 of them at each of two loads.
LIVES = 20.0 + 5.0 * np.arange(30.0)
LOADS = np.repeat([[0.0], [1.0]], 15, axis=0)


@pytest.mark.parametrize(
    "made",
    [
        lambda: surv.Weibull.fit(LIVES),
        lambda: surv.Weibull.fit(LIVES, c=[0, 0, 1] * 10),
        lambda: surv.Weibull.fit(LIVES, offset=True),
        lambda: surv.Weibull.fit(LIVES, how="MPS"),
        lambda: surv.LogNormal.fit(LIVES),
        lambda: surv.WeibullPH.fit(LIVES, LOADS).at([1.0]),
    ],
)
def test_a_fit_just_made_is_one_model(made):
    # From 0.37 surpyval works out part of a fit (how it was found) when it
    # is first asked for, as by a copy, which is no change of the fit: taken
    # for one, each node of one fit had a fit of its own, drawn apart.
    fit = made()
    nodes = NonRepairableRBD(PAIR, {"a": fit, "b": fit}).reliabilities
    assert nodes["a"] is nodes["b"] is own(fit)
    repr(fit)
    for name in ("res", "fitting_info", "optimizer", "maximum"):
        getattr(fit, name, None)
    assert own(fit) is nodes["a"]


def test_nothing_changes_for_a_model_left_as_it_is():
    for first in (
        W([100.0, 2.0], gamma=5.0, lfp_p=0.7),
        catalogue.fitted_life(),
        catalogue.wear(),
        catalogue.bayes_life(),
        catalogue.royston_parmar_life(),
        mixture(),
    ):
        taken = own(first)
        assert taken is not first and type(taken) is type(first)
        assert json.dumps(taken.to_dict(), default=str) == json.dumps(
            first.to_dict(), default=str
        )
        for name in ("sf", "ff", "hf", "Hf", "df"):
            theirs = getattr(first, name)(TIMES)
            assert np.array_equal(getattr(taken, name)(TIMES), theirs)
        assert taken.mean() == first.mean()
        assert same(
            pickle.loads(pickle.dumps(taken)).sf(TIMES), first.sf(TIMES)
        )


def test_a_model_read_from_a_diagram_and_changed():
    # It is the diagram's own, but a new diagram takes it as it is.
    rbd = NonRepairableRBD(ONE, {"a": E([0.01])})
    life = rbd.reliabilities["a"]
    assert rbd.mean() == pytest.approx(100.0)
    life.params = np.array([0.02])
    assert NonRepairableRBD(ONE, {"a": life}).mean() == pytest.approx(50.0)


def test_the_specs_given_may_be_changed_too():
    task = {"policy": "age", "interval": 60.0}
    component = {**spec(W([100.0, 2.0])), "preventive": task}
    rbd = RepairableRBD(ONE, {"a": component})
    saved, value = rbd.to_dict(), rbd.mean_availability()
    task["interval"] = 10.0
    component["repairability"] = E([5.0])
    assert rbd.to_dict() == saved
    assert rbd.with_levers({}).mean_availability() == value


# -- The copies themselves -------------------------------------------------


def test_a_copy_is_the_same_until_the_model_changes():
    model = W([100.0, 2.0])
    first = own(model)
    assert own(model) is first and own(first) is first
    assert not np.shares_memory(first.params, model.params)
    model.params[0] = 50.0
    second = own(model)
    assert second is not first and second.params[0] == 50.0
    # What a model has worked out is no change of it.
    model.mean()
    assert own(model) is second


class Remembers(Mine):
    """A user's own life, which keeps what it has worked out."""

    def sf(self, x):
        self.asked = getattr(self, "asked", 0) + 1
        return super().sf(x)


def test_a_life_that_remembers_is_one_life_at_two_nodes():
    life = Remembers(0.01)
    for _ in range(2):
        rbd = NonRepairableRBD(PAIR, {"a": life, "b": life})
        assert rbd.sf(10.0) == pytest.approx(1 - (1 - np.exp(-0.1)) ** 2)
        a, b = rbd.reliabilities["a"], rbd.reliabilities["b"]
        assert a is b and own(a) is a
        life.sf(1.0)


def test_what_counts_as_a_change():
    life = Mine(1)
    first = own(life)
    life.limit = float("nan")
    second = own(life)
    assert second is not first
    life.limit = float("nan")
    assert own(life) is second
    for rate in (
        1.0,
        True,
        np.ones(1),
        np.ones(1, dtype=int),
        np.ones((1, 1)),
    ):
        before = own(life)
        life.rate = rate
        assert own(life) is not before
    life.rate = np.array([np.nan])
    before = own(life)
    life.rate = np.array([np.nan])
    assert own(life) is before


def test_what_is_no_model_is_left_as_it_is():
    for value in (
        None,
        3.0,
        "instant",
        surv.Weibull,
        Mine,
        np.zeros(2),
        stats.beta(2, 5),
    ):
        assert own(value) is value
    rbd = NonRepairableRBD(ONE, {"a": E([0.01])})
    assert own(rbd) is rbd


def test_containers_given_twice_are_still_one():
    pump = {"reliability": E([0.1])}
    both = owned({"a": pump, "b": pump, "c": (pump, [1.0])})
    assert both["a"] is both["b"] is both["c"][0] is not pump
    assert both["c"][1] == [1.0]


class Slots:
    """A life that can be neither looked into nor weakly referenced."""

    __slots__ = ("rate",)
    sf, ff = Mine.sf, Mine.ff


class NoCopy(Mine):
    def __copy__(self):
        raise RuntimeError("there is one of me")


def test_a_life_that_cannot_be_copied_is_taken_as_it_is():
    slots = Slots()
    slots.rate = 0.01
    for life in (slots, NoCopy(0.01)):
        assert own(life) is life
        rbd = NonRepairableRBD(ONE, {"a": life})
        assert rbd.sf(10.0) == pytest.approx(np.exp(-0.1))


def test_a_life_that_holds_itself_and_a_model():
    life = Mine(0.01)
    life.itself, life.inner, life.nan = life, W([100.0, 2.0]), np.nan
    first = own(life)
    assert own(life) is first and first.inner is own(life.inner)
    life.inner.params[0] = 50.0
    assert own(life) is not first and own(life).inner.params[0] == 50.0
    # What an object of a user's class keeps for itself is no change.
    first.asked = 1
    assert own(first) is first


def test_a_copy_goes_with_its_model():
    gc.collect()
    model = W([100.0, 2.0])
    taken = weakref.ref(own(model))
    keys = {id(model), id(taken())}
    assert keys <= set(_KEPT)
    del model
    gc.collect()
    assert taken() is None and not keys & set(_KEPT)


def test_nothing_is_said_as_python_ends():
    script = (
        "import surpyval as surv\n"
        "from repyability import NonRepairableRBD\n"
        "life = surv.Exponential.from_params([0.01])\n"
        "surv.kept = life\n"
        "rbd = NonRepairableRBD([('s', 'a'), ('a', 't')], {'a': life})\n"
    )
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0 and not done.stderr


def test_threads_given_one_model_take_one_copy():
    model, start, found = W([100.0, 2.0]), threading.Barrier(8), []

    def take():
        start.wait()
        found.append(own(model))

    threads = [threading.Thread(target=take) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(found) == 8 and len({id(one) for one in found}) == 1
