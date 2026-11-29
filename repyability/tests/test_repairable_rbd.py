from collections import defaultdict

import numpy as np
import pytest
import surpyval as surv

from repyability.rbd._streams import FAILURE, REPAIR
from repyability.rbd.repairable_rbd import RepairableRBD
from repyability.tests.keyed_draws import KeyedDraws


def test_repairable_rbd_missing_repairability_component():
    """
    Checks that a ValueError is raised when a component isn't provided
    with a repairability distribution.
    """
    components = {
        "no_repairability": {
            "reliability": surv.LogNormal.from_params([0.1, 0.2])
        }
    }
    edges = [
        ("input_node", "no_repairability"),
        ("no_repairability", "output_node"),
    ]
    with pytest.raises(ValueError, match="needs a 'repairability'"):
        RepairableRBD(edges, components)


def test_a_component_is_a_spec_a_unit_or_an_rbd():
    # Anything else is refused when the RBD is built, not at its first
    # analysis: a Repairable (imperfect repair) cannot be a node, and a
    # bare lifetime model needs a repair model beside it.
    from surpyval.recurrent import CrowAMSAA

    from repyability.repairable import Repairable

    edges = [("s", "a"), ("a", "t")]
    unit = Repairable(CrowAMSAA.from_params([100.0, 1.5]))
    with pytest.raises(TypeError, match="'a' is a Repairable.*imperfect"):
        RepairableRBD(edges, {"a": unit})
    life = surv.Weibull.from_params([10.0, 2.0])
    with pytest.raises(TypeError, match="needs its repairs too"):
        RepairableRBD(edges, {"a": life})


# One component, one simulation, tests simple case
def test_repairable_rbd_availability_one_component_1N():
    """
    The goal here is to, for only one simulation, test if the availability
    is being calculated correctly. We're achieving this by seeding the numpy
    random number generator. NOTE: This of course means that this test is
    coupled to surpyval's .random() implementation!
    """
    # Get a random seed
    seed = np.random.randint(0, 100)

    # Make a Repairable RBD which has only one non-input/output component
    # This component has an exponential distribution for both it's
    # reliability and repairability
    reliability_dist = surv.Exponential.from_params([0.25])
    repairability_dist = surv.Exponential.from_params([0.5])

    rbd = RepairableRBD(
        edges=[
            ("s", "c"),
            ("c", "t"),
        ],
        components={
            "c": {
                "reliability": reliability_dist,
                "repairability": repairability_dist,
            }
        },
    )

    # Before anything, set the numpy seed
    np.random.seed(seed)

    # Let's run the sim for 50 units of time
    t_simulation = 50
    draws = KeyedDraws(rbd, t_simulation, seed)

    # Form expected availability
    # At t=0, availability=1 (it starts working)
    exp_t = [0]
    exp_availability = [1]

    # Get first failure event
    t_next_event = draws.next(("c",), FAILURE)
    is_comp_working = True

    while t_next_event < t_simulation:
        if is_comp_working:
            # Failure event to be applied
            exp_t.append(t_next_event)
            exp_availability.append(0)
            is_comp_working = False

            # And get the next repair event
            # (the current time + the next event random sample)
            t_next_event += draws.next(("c",), REPAIR)

        else:
            # Repair event to be applied
            exp_t.append(t_next_event)
            exp_availability.append(1)
            is_comp_working = True

            # And get the next failure event
            t_next_event += draws.next(("c",), FAILURE)

    # Now check if expected == actual, remembering to reset the seed
    np.random.seed(seed)
    simulation_results = rbd.availability(
        t_simulation=t_simulation, mc_samples=1
    )
    actual_t = simulation_results["timeline"]
    actual_availability = simulation_results["availability"]

    assert pytest.approx(exp_t) == actual_t[:-1]
    assert pytest.approx(exp_availability) == actual_availability[:-1]


# One component, ten simulations, tests the 0:N simulation loop
def test_repairable_rbd_availability_one_component_10N():
    """
    Basically a copy of test_repairable_rbd_availability_one_component_1N but
    performs 10 simulations. NOTE: Again, this is coupled with surpyval's
    .random() implementation.
    (See test_repairable_rbd_availability_one_component_1N()'s docstring.)
    """
    # Get a random seed
    seed = np.random.randint(0, 100)

    # Make a Repairable RBD which has only one non-input/output component
    # This component has an exponential distribution for both it's
    # reliability and repairability
    reliability_dist = surv.Exponential.from_params([0.25])
    repairability_dist = surv.Exponential.from_params([0.5])

    rbd = RepairableRBD(
        edges=[
            ("s", "c"),
            ("c", "t"),
        ],
        components={
            "c": {
                "reliability": reliability_dist,
                "repairability": repairability_dist,
            }
        },
    )

    # Before anything, set the numpy seed
    np.random.seed(seed)

    # Let's run the sim for 50 units of time
    t_simulation = 50
    draws = KeyedDraws(rbd, t_simulation, seed)

    # Form expected availability
    # At t=0, availability=1 (it starts working)
    exp_timeline: defaultdict = defaultdict(lambda: 0)

    # Perform 10 simulations
    n_simulations = 10
    for i in range(n_simulations):
        # Set initial availability to 1 again
        exp_timeline[0] += 1

        # Get first failure event
        t_next_event = draws.next(("c",), FAILURE, i)
        is_comp_working = True

        while t_next_event < t_simulation:
            if is_comp_working:
                # Failure event to be applied
                exp_timeline[t_next_event] -= 1
                is_comp_working = False

                # And get the next repair event
                # (the current time + the next event random sample)
                t_next_event += draws.next(("c",), REPAIR, i)

            else:
                # Repair event to be applied
                exp_timeline[t_next_event] += 1
                is_comp_working = True

                # And get the next failure event
                t_next_event += draws.next(("c",), FAILURE, i)

    # Make the time and availability lists, sorted by time
    exp_t = sorted(exp_timeline.keys())
    exp_availability = np.array([exp_timeline[t_key] for t_key in exp_t])
    exp_availability = exp_availability.cumsum() / n_simulations

    # Now check if expected == actual, remembering to reset the seed
    np.random.seed(seed)
    simulation_results = rbd.availability(
        t_simulation=t_simulation, mc_samples=n_simulations
    )
    actual_t = simulation_results["timeline"]
    actual_availability = simulation_results["availability"]

    # Remove last element, which is the same as the second last
    assert pytest.approx(exp_t) == actual_t[:-1]
    assert pytest.approx(exp_availability) == actual_availability[:-1]


# Two parallel components, one simulation, tests the triaging of component
# events
def test_repairable_rbd_availability_two_parallel_components_1N():
    """
    We're gonna make a 2-component parallel RBD, and simulate availability
    once to test the component-event-triaging of availability(). NOTE: Again,
    this is coupled with surpyval's .random() implementation.
    (See test_repairable_rbd_availability_one_component_1N()'s docstring.)
    """

    # Make a two-component parallel RepairableRBD
    # We're just using identical exponential distributions for each for
    # simplicity
    reliability_dist = surv.Exponential.from_params([0.25])
    repairability_dist = surv.Exponential.from_params([0.5])
    rbd = RepairableRBD(
        edges=[
            ("s", "c1"),
            ("c1", "t"),
            ("s", "c2"),
            ("c2", "t"),
        ],
        components={
            "c1": {
                "reliability": reliability_dist,
                "repairability": repairability_dist,
            },
            "c2": {
                "reliability": reliability_dist,
                "repairability": repairability_dist,
            },
        },
    )

    # Before anything, set the numpy seed randomly
    seed = np.random.randint(0, 100)
    np.random.seed(seed)
    draws = KeyedDraws(rbd, 50, seed)

    # Get the first failure event for each component
    next_component_events = {
        "c1": {
            "component": "c1",
            "type": "failure",
            "time": draws.next(("c1",), FAILURE),
        },
        "c2": {
            "component": "c2",
            "type": "failure",
            "time": draws.next(("c2",), FAILURE),
        },
    }

    # Keep track of component states, they both start working
    component_states = {"c1": True, "c2": True}

    # Helper function to determine from component_states if system is working
    def is_system_working():
        return component_states["c1"] or component_states["c2"]

    # Helper function to get the next event from next_component_events
    def get_next_event():
        if (
            next_component_events["c1"]["time"]
            < next_component_events["c2"]["time"]
        ):
            return next_component_events["c1"]
        else:
            return next_component_events["c2"]

    # Let's run the sim for 50 units of time
    t_simulation = 50

    # Keep track of the system's state, it starts off working
    prev_system_state = True

    # Form expected availability
    # At t=0, availability=1 (it starts working)
    exp_t = [0]
    exp_availability = [1]

    # Get the first failure event
    next_event = get_next_event()

    # While the next event's time is in the simulation
    while next_event["time"] < t_simulation:
        # This event's component
        component = next_event["component"]

        # If the next event is a failure, set the component's state to not
        # working, and if the system was previously working, but is now
        # not working, record this in exp_availability, and add a new
        # repair event to next_component_states
        if next_event["type"] == "failure":
            component_states[component] = False
            if prev_system_state and not is_system_working():
                exp_t.append(next_event["time"])
                exp_availability.append(0)
                prev_system_state = False

            next_component_events[component] = {
                "component": component,
                "type": "repair",
                "time": next_event["time"] + draws.next((component,), REPAIR),
            }

        # Else, the next event is a repair, set the component's state to
        # working, and if the system was previously not working, but is now
        # working, record this in exp_availability, and add a new
        # failure event to next_component_states
        else:
            component_states[component] = True
            if not prev_system_state and is_system_working():
                exp_t.append(next_event["time"])
                exp_availability.append(1)
                prev_system_state = True

            next_component_events[component] = {
                "component": component,
                "type": "failure",
                "time": next_event["time"] + draws.next((component,), FAILURE),
            }

        # Get next event
        next_event = get_next_event()

    # Now check if expected == actual, remembering to reset the seed
    np.random.seed(seed)
    simulation_results = rbd.availability(
        t_simulation=t_simulation, mc_samples=1
    )
    actual_t = simulation_results["timeline"]
    actual_availability = simulation_results["availability"]

    assert pytest.approx(exp_t) == actual_t[:-1]
    assert pytest.approx(exp_availability) == actual_availability[:-1]


# Two series components, one simulation, tests the triaging of component events
def test_repairable_rbd_availability_two_series_components_1N():
    """
    We're gonna make a 2-component series RBD, and simulate availability
    once to test the component-event-triaging of availability(). NOTE: Again,
    this is coupled with surpyval's .random() implementation.
    (See test_repairable_rbd_availability_one_component_1N()'s docstring.)
    """

    # Make a two-component series RepairableRBD
    # We're just using identical exponential distributions for each for
    # simplicity
    reliability_dist = surv.Exponential.from_params([0.25])
    repairability_dist = surv.Exponential.from_params([0.5])
    rbd = RepairableRBD(
        edges=[
            ("s", "c1"),
            ("c1", "c2"),
            ("c2", "t"),
        ],
        components={
            "c1": {
                "reliability": reliability_dist,
                "repairability": repairability_dist,
            },
            "c2": {
                "reliability": reliability_dist,
                "repairability": repairability_dist,
            },
        },
    )

    # Before anything, set the numpy seed randomly
    seed = np.random.randint(0, 100)
    np.random.seed(seed)
    draws = KeyedDraws(rbd, 50, seed)

    # Get the first failure event for each component
    next_component_events = {
        "c1": {
            "component": "c1",
            "type": "failure",
            "time": draws.next(("c1",), FAILURE),
        },
        "c2": {
            "component": "c2",
            "type": "failure",
            "time": draws.next(("c2",), FAILURE),
        },
    }

    # Keep track of component states, they both start working
    component_states = {"c1": True, "c2": True}

    # Helper function to determine from component_states if system is working
    def is_system_working():
        return component_states["c1"] and component_states["c2"]

    # Helper function to get the next event from next_component_events
    def get_next_event():
        if (
            next_component_events["c1"]["time"]
            < next_component_events["c2"]["time"]
        ):
            return next_component_events["c1"]
        else:
            return next_component_events["c2"]

    # Let's run the sim for 50 units of time
    t_simulation = 50

    # Keep track of the system's state, it starts off working
    prev_system_state = True

    # Form expected availability
    # At t=0, availability=1 (it starts working)
    exp_t = [0]
    exp_availability = [1]

    # Get the first failure event
    next_event = get_next_event()

    # While the next event's time is in the simulation
    while next_event["time"] < t_simulation:
        # This event's component
        component = next_event["component"]

        # If the next event is a failure, set the component's state to not
        # working, and if the system was previously working, but is now
        # not working, record this in exp_availability, and add a new
        # repair event to next_component_states
        if next_event["type"] == "failure":
            component_states[component] = False
            if prev_system_state and not is_system_working():
                exp_t.append(next_event["time"])
                exp_availability.append(0)
                prev_system_state = False

            next_component_events[component] = {
                "component": component,
                "type": "repair",
                "time": next_event["time"] + draws.next((component,), REPAIR),
            }

        # Else, the next event is a repair, set the component's state to
        # working, and if the system was previously not working, but is now
        # working, record this in exp_availability, and add a new
        # failure event to next_component_states
        else:
            component_states[component] = True
            if not prev_system_state and is_system_working():
                exp_t.append(next_event["time"])
                exp_availability.append(1)
                prev_system_state = True

            next_component_events[component] = {
                "component": component,
                "type": "failure",
                "time": next_event["time"] + draws.next((component,), FAILURE),
            }

        # Get next event
        next_event = get_next_event()

    # Now check if expected == actual, remembering to reset the seed
    np.random.seed(seed)
    simulation_results = rbd.availability(
        t_simulation=t_simulation, mc_samples=1
    )
    actual_t = simulation_results["timeline"]
    actual_availability = simulation_results["availability"]

    assert pytest.approx(exp_t) == actual_t[:-1]
    assert pytest.approx(exp_availability) == actual_availability[:-1]


def test_one_nested_rbd_object_for_two_nodes_is_copied_when_built():
    # A nested diagram carries its simulation state, so one object given
    # for two nodes gives the second its own copy as the diagram is built
    # (it was refused; see test_subsystem_reuse.py): the diagram is the
    # one with a deep copy given.
    import copy

    E = surv.Exponential.from_params
    inner = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": E([0.2]), "repairability": E([1.0])}},
    )
    edges = [("s", "x"), ("s", "y"), ("x", "t"), ("y", "t")]
    shared = RepairableRBD(edges, {"x": inner, "y": inner})
    assert shared.components["x"] is inner
    assert shared.components["y"] is not inner
    twice = RepairableRBD(edges, {"x": inner, "y": copy.deepcopy(inner)})
    for rbd in (shared, twice):
        assert rbd.mean_availability() == pytest.approx(1 - (1 / 6) ** 2)
    np.testing.assert_array_equal(
        shared.availability(10.0, mc_samples=10, seed=0).uptimes,
        twice.availability(10.0, mc_samples=10, seed=0).uptimes,
    )
