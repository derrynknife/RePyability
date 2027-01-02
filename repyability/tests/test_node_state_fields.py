"""No field of a ``NodeState`` is taken without a word: whatever method is
given a state with a field set, it gives another answer than without it, or
refuses, naming the component or the field, or the field rightly changes
nothing, which ``changes_nothing`` says when.

The fields are ``NodeState``'s own, the methods those whose signature takes a
state, and the kinds of node the capability matrix's: a new one of any is
asked too. The methods are called as ``test_analysis_routes`` calls them.
"""

import dataclasses
import inspect
import warnings
from collections.abc import Mapping
from functools import partial

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    NodeState,
    NonRepairableRBD,
    RepairableRBD,
    SimulationChunk,
    run_shard,
)
from repyability.rbd._degradation import is_degradation
from repyability.rbd._demands import DemandTimesLife
from repyability.rbd._model_utils import is_exponential, is_fixed_probability
from repyability.tests import catalogue
from repyability.tests.capabilities import NODES
from repyability.tests.test_analysis_routes import (
    NONREPAIRABLE_CALLS,
    REPAIRABLE_CALLS,
    quiet_logs,
)

W = surv.Weibull.from_params
E = surv.Exponential.from_params
REFUSALS = (NotImplementedError, ValueError)
#: The arguments that take a state.
GIVEN = ("state", "start_state")
#: The times asked for, where a method takes some.
TIMES = [10.0, 200.0]

#: The diagram each method of ``RepairableRBD`` is asked on, where it is not
#: ``USUAL`` (which refuses it, or whose one simulation says too little).
USUAL = "upgraded at a time, tested"
ASKED_ON = {
    "best_switch_time": "covariate schedule, proportional hazards, maintained",
    "compare_npv": "minimal repair, repairs that take time",
    "delivery": "degrading capacity",
    "first_failure_sf": "tested, Weibull",
    "initialize_event_queue": "inspected",
    "mean_time_to_first_failure": "tested, Weibull",
    "mission_capacity": "Markov component, capacities",
    "next_actions": "a plan valued alone",
    "npv_distribution": "minimal repair, repairs that take time",
    "plan_vs_actual": "one_model_two_nodes",
    "point_capacity": "Markov component, capacities",
    "value_now": "a plan valued alone",
}
#: Kinds of node whose states are taken as another's are, and that take
#: several seconds: the kind asked instead.
AS_ANOTHER = {
    "a delay before the repair": "a delay before a limited crew",
    "koon": "costed_pairs",
    "operated part of the time, maintained by running hours": (
        "age replacement, priced"
    ),
    "upgraded at a time, age-replaced": "upgraded at a time",
    "upgraded at a time, tests of varying length": (
        "upgraded at a time, tests that take time"
    ),
    "upgraded at a time, the unit in service kept": (
        "upgraded at a time, tested, the unit in service kept"
    ),
}


def take_states(cls) -> list:
    """Each public method of ``cls`` that takes the components' states, with
    the argument that takes them (a method may have two)."""
    return [
        (name, argument)
        for name, method in inspect.getmembers(cls, callable)
        if not name.startswith("_")
        for argument in GIVEN
        if argument in inspect.signature(method).parameters
    ]


class From:
    """``rbd``, its method ``name`` asked with the states ``now`` as its
    ``argument``, and over time where it takes the long run too."""

    def __init__(self, rbd, name, argument, now):
        self._rbd, self._name = rbd, name
        self._argument, self._now = argument, now

    def __getattr__(self, name):
        found = getattr(self._rbd, name)
        return partial(self._ask, found) if name == self._name else found

    def _ask(self, method, *args, **given):
        # Compared with itself, a system says nothing of its state.
        args = [better(a._rbd) if isinstance(a, From) else a for a in args]
        takes = inspect.signature(method)
        given[self._argument] = self._now
        if self._name == "uncertainty_importance":
            given["of"] = "point_availability"
        placed = takes.bind_partial(*args, **given).arguments
        if "x" in takes.parameters and "x" not in placed:
            given["x"] = TIMES[-1] if self._name == "tornado" else TIMES
        elif self._name == "barlow_proschan_importance":
            given["window"] = TIMES[-1]
        return method(*args, **given)


def better(rbd):
    """``rbd`` with another component, beside the one whose state is given,
    that lasts longer."""
    beside = list(rbd.components)[1]
    lever = next(each for each in rbd.levers() if each.key == beside)
    return rbd.with_levers({lever: 0.5 * lever.value})


def the_unit(rbd):
    """The component whose state is given: the first, which is the one that
    a catalogue's diagram is there for; in a nested diagram, its first."""
    diagram, path = rbd, []
    while True:
        models = getattr(diagram, "components", None)
        path.append(next(iter(models or diagram.reliabilities)))
        if models is None or not isinstance(models[path[-1]], RepairableRBD):
            return diagram, path
        diagram = models[path[-1]]


def life_of(diagram, node):
    """The life of a component of a diagram of either kind."""
    if isinstance(diagram, NonRepairableRBD):
        return diagram.reliabilities[node]
    return getattr(diagram.components[node], "reliability", None)


def changes_nothing(rbd, field) -> bool:
    """Whether ``field`` rightly changes nothing of the component of
    ``the_unit``: the age of a life that is as likely to end at any age (a
    constant rate, or a chance each time it is called on), unless tests find
    its failures, and how long an exponential repair has been going on."""
    diagram, path = the_unit(rbd)
    life = life_of(diagram, path[-1])
    if field == "age":
        return path[-1] not in getattr(diagram, "_inspection", {}) and (
            is_fixed_probability(life)
            or isinstance(life, DemandTimesLife)
            or np.isclose(life.sf(320.0), life.sf(120.0) * life.sf(200.0))
        )
    return field == "down_for" and is_exponential(
        diagram.components[path[-1]].time_to_replace
    )


def calendar_of(diagram, node):
    """The interval of a component's work on dates, None for none."""
    for work in ("_inspection", "_preventive"):
        schedule = getattr(diagram, work, {}).get(node)
        if schedule is not None and getattr(schedule, "policy", "") != "age":
            return schedule.interval
    return None


def fields_of(rbd) -> dict:
    """For each field of a ``NodeState``, the fields of a state without it
    and of the same state with it, for the component of ``the_unit``."""
    diagram, path = the_unit(rbd)
    node = path[-1]
    # (A process's wear is next to nothing at the other lives' age.)
    worn = is_degradation(life_of(diagram, node))
    up: dict = {"age": 400.0 if worn else 120.0}
    on_dates = calendar_of(diagram, node)
    if on_dates is not None:
        up["since_scheduled"] = 0.8 * on_dates
    down = {"alive": False}
    return {
        "age": ({**up, "age": 0.0}, up),
        "alive": (up, down),
        "down_for": (down, {**down, "down_for": 3.0}),
        "maintenance": (down, {**down, "maintenance": True}),
        "since_scheduled": (
            {**up, "since_scheduled": 0.0},
            {**up, "since_scheduled": 0.8 * (on_dates or 100.0)},
        ),
        "stationary": ({}, {"stationary": True}),
        "virtual_age": (up, {**up, "virtual_age": 90.0}),
        "level": ({**up, "level": 1.0}, {**up, "level": 7.5}),
        "model": (up, {**up, "model": W([200.0, 3.0])}),
        "start_probability": (up, {**up, "start_probability": 0.5}),
        "due_in": (up, {**up, "due_in": 30.0}),
        "state": ({}, {"state": "degraded"}),
    }


def said(value) -> list:
    """What a result says, in order: its numbers and its words, less the
    states it was given and a run's settings, which only say back what was
    asked."""
    if isinstance(value, NodeState):
        return []
    if isinstance(value, SimulationChunk):
        return said(value.to_dict()["totals"])
    if isinstance(value, bytes):  # a shard, which is run
        return said(SimulationChunk.from_npz(run_shard(value)))
    if isinstance(value, Mapping):
        return [one for each in value.values() for one in said(each)]
    if dataclasses.is_dataclass(value):
        return said({f: getattr(value, f) for f in vars(value)})
    if isinstance(value, np.ndarray):
        return said(value.tolist())
    if isinstance(value, (list, tuple)):
        return [one for each in value for one in said(each)]
    return [value]


def the_same(one: list, other: list) -> bool:
    """Whether two results say the same, but for the rounding."""
    return len(one) == len(other) and all(
        (
            np.isclose(a, b, rtol=1e-9, atol=1e-15, equal_nan=True)
            if isinstance(a, (int, float)) and isinstance(b, (int, float))
            else a == b
        )
        for a, b in zip(one, other)
    )


def silent_fields(rbd, name, argument="state") -> list:
    """The fields that method ``name`` of ``rbd`` takes and gives the same
    answer with as without, when it should not; None if it refuses ``rbd``
    whatever the state."""
    repairable = isinstance(rbd, RepairableRBD)
    call = (REPAIRABLE_CALLS if repairable else NONREPAIRABLE_CALLS)[name]
    _, path = the_unit(rbd)
    answers: dict = {}

    def answer(given):
        """What the method says from a state of these fields, or its
        refusal."""
        key = repr(sorted(given.items()))
        if key not in answers:
            try:
                now = NodeState(**given)
                for node in reversed(path):
                    now = {node: now}
                answers[key] = said(call(From(rbd, name, argument, now)))
            except REFUSALS as error:
                answers[key] = error
        return answers[key]

    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(answer({}), Exception):
            return None
        for field, (without, given) in fields_of(rbd).items():
            found, before = answer(given), answer(without)
            if isinstance(found, Exception):
                named = repr(path[-1]) in str(found) or field in str(found)
                assert named, (field, str(found))
            elif (
                not isinstance(before, Exception)
                and the_same(before, found)
                and not changes_nothing(rbd, field)
            ):
                out.append(field)
    return out


def test_every_field_is_asked_about():
    asked = fields_of(catalogue.nonrepairable_kinds()["plain"])
    assert set(asked) == {f.name for f in dataclasses.fields(NodeState)}


@pytest.fixture(scope="module")
def nonrepairable():
    return catalogue.nonrepairable_kinds()


@pytest.fixture(scope="module")
def repairable():
    return catalogue.repairable_kinds()


@pytest.mark.parametrize("name, argument", take_states(NonRepairableRBD))
def test_no_method_of_a_nonrepairable_diagram_passes_over_a_field(
    nonrepairable, name, argument
):
    assert silent_fields(nonrepairable["plain"], name, argument) == []


@pytest.mark.parametrize("name, argument", take_states(RepairableRBD))
def test_no_method_of_a_repairable_diagram_passes_over_a_field(
    repairable, name, argument
):
    rbd = repairable[ASKED_ON.get(name, USUAL)]
    assert silent_fields(rbd, name, argument) == []


@pytest.mark.parametrize(
    "kind", [kind for _, kind in NODES["NonRepairableRBD"]]
)
def test_no_kind_of_node_passes_over_a_field(nonrepairable, kind):
    assert silent_fields(nonrepairable[kind], "sf_given_state") in ([], None)


@pytest.mark.parametrize(
    "kind",
    [kind for _, kind in NODES["RepairableRBD"] if kind not in AS_ANOTHER],
)
def test_no_kind_of_component_passes_over_a_field(repairable, kind):
    rbd = repairable[kind]
    # The exact methods' curves, and the event loop.
    assert silent_fields(rbd, "point_unavailability") in ([], None)
    assert silent_fields(rbd, "simulate_chunk") == []


# -- the same, by hand -----------------------------------------------------

ONE = [("s", "a"), ("a", "t")]
#: A valve that is opened every two years (in hours) to see that it works.
VALVE = {
    "reliability": E([1.5e-6]),
    "repairability": E([1 / 24]),
    "inspection": {"interval": 17_520.0},
}


@pytest.mark.parametrize(
    "state, instead",
    [
        (NodeState(age=5.0, virtual_age=3.0), "sum of the two as its age"),
        (NodeState(age=5.0, since_scheduled=3.0), "give its age alone"),
        (NodeState(stationary=True), "give its age"),
        (NodeState(age=5.0, due_in=3.0), "'preventive'"),
        (NodeState(alive=False, down_for=3.0), "give alive=False alone"),
        (NodeState(alive=False, maintenance=True), "give alive=False alone"),
        (NodeState(state="degraded"), "as model= the MarkovComponent"),
    ],
)
def test_a_diagram_that_is_not_repaired_refuses_what_is_of_repair(
    state, instead
):
    rbd = NonRepairableRBD(ONE, {"a": W([1000.0, 2.0])})
    with pytest.raises(ValueError, match="state of node 'a'") as error:
        rbd.sf_given_state(100.0, {"a": state})
    assert instead in str(error.value)


def test_a_unit_kept_at_a_virtual_age_is_of_the_sum():
    life = W([1000.0, 2.0])
    rbd = NonRepairableRBD(ONE, {"a": life})
    assert rbd.sf_given_state(
        100.0, {"a": NodeState(age=800.0)}
    ) == pytest.approx(life.sf(900.0) / life.sf(800.0), rel=1e-12)


@pytest.mark.parametrize("nested", [False, True])
def test_a_repairable_diagrams_draws_refuse_a_units_own_model(nested):
    life = surv.Weibull.fit(np.array([300.0, 500.0, 800.0, 900.0, 1400.0]))
    unit = {"reliability": life, "repairability": E([0.1])}
    rbd = RepairableRBD(ONE, {"a": unit})
    state = {"a": NodeState(age=50.0, model=W([200.0, 3.0]))}
    uncertain = {"a": "fit"}
    if nested:
        rbd = RepairableRBD([("s", "sub"), ("sub", "t")], {"sub": rbd})
        state, uncertain = {"sub": state}, {"sub": uncertain}
    for ask in (
        lambda **given: rbd.point_availability_uncertainty(
            100.0, n_draws=3, seed=1, **given
        ),
        lambda **given: rbd.mission_availability_uncertainty(
            100.0, n_draws=3, seed=1, **given
        ),
        lambda **given: rbd.uncertainty_importance(
            of="point_availability", x=100.0, **given
        ),
        lambda **given: rbd.expected_npv_uncertainty(
            100.0, value_rate=1.0, n_draws=3, seed=1, **given
        ),
    ):
        with pytest.raises(ValueError, match="'a'.*as certain.*Leave it out"):
            ask(uncertainty=uncertain, state=state)


def test_a_tested_component_needs_its_age_and_its_last_test():
    rbd = RepairableRBD(ONE, {"a": VALVE})
    hours = 12_000.0
    # Put in and never tested since, it has failed unseen if it has failed.
    both = {"a": NodeState(age=hours, since_scheduled=hours)}
    unseen = -np.expm1(-1.5e-6 * hours)
    assert unseen == pytest.approx(0.01784, abs=5e-6)
    assert rbd.point_unavailability(0.0, state=both) == pytest.approx(
        unseen, rel=1e-12
    )
    # One of the two does not say so.
    with pytest.raises(ValueError, match="give its age too"):
        NodeState(since_scheduled=hours)
    with pytest.raises(ValueError, match="'a' is tested.*since_scheduled"):
        rbd.point_unavailability(0.0, state={"a": NodeState(age=hours)})
    with pytest.raises(ValueError, match="'a' is tested.*since_scheduled"):
        rbd.availability(
            100.0, mc_samples=2, seed=1, state={"a": NodeState(age=hours)}
        )
    # A unit put in now, or known to be working now, has not failed.
    for known in (
        NodeState(age=0.0, since_scheduled=hours),
        NodeState(age=hours, since_scheduled=0.0),
        NodeState(),
    ):
        assert rbd.point_unavailability(0.0, state={"a": known}) == 0.0


def test_a_state_without_an_age_is_of_age_0():
    assert NodeState().age == 0.0 and NodeState() == NodeState(age=0.0)
    down = NodeState(alive=False, since_scheduled=5.0)
    assert dataclasses.replace(down, alive=True) == NodeState(
        age=0.0, since_scheduled=5.0
    )


def test_a_plan_started_in_the_long_run_does_not_say_how_old_a_unit_is(
    repairable,
):
    rbd = repairable["one_model_two_nodes"]
    for start in ("stationary", NodeState(stationary=True)):
        with pytest.raises(NotImplementedError, match="'a'.*start_state"):
            rbd.plan_vs_actual(
                quiet_logs(rbd),
                100.0,
                200.0,
                value_rate=1.0,
                start_state={"a": start},
            )
