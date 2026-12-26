"""The routes of a fault tree, a network and an event tree of repaired
events ask what their methods ask: each analysis that refuses an event says
so, with the method's own message, and one that does not is worked out."""

import warnings

import pytest
import surpyval as surv

from repyability import BetaFactor, CCFGroup, EventTree, FaultTree, Network

W, E = surv.Weibull.from_params, surv.Exponential.from_params
MEND = E([0.1])
T = 250.0


def in_tests(life, **more):
    return {
        "reliability": life,
        "repairability": MEND,
        "inspection": {"interval": 100.0},
        **more,
    }


EVENTS = {
    "some dead": in_tests(W([1000, 2], gamma=-300)),
    "a ratio and a share": in_tests(W([1000, 2], hr=2.0, lfp_p=0.9)),
    "tested": in_tests(W([1000, 2])),
    "tested, at a constant rate": in_tests(E([1e-3])),
    "plain": {"reliability": E([1e-3]), "repairability": MEND},
    "wearing": {"reliability": W([1000, 2]), "repairability": MEND},
}
OVER_TIME = {
    "point_unavailability": (T,),
    "failure_frequency": (T,),
    "expected_failures": (T,),
}
TREE = {
    "top_event_probability": (T,),
    "gate_probabilities": (T,),
    "birnbaum_importance": (T,),
    "mean_unavailability": (T,),
    "system_failure_frequency": (),
    **OVER_TIME,
}
NET = {
    "point_availability": (T,),
    "mission_unavailability": (T,),
    "mean_availability": (),
    "mean_unavailability": (),
    "system_failure_frequency": (),
    **OVER_TIME,
}


def tree(event, **more):
    return FaultTree(
        {"top": ("and", ["a", "b"])}, {"a": event, "b": event}, **more
    )


def ask(system, name, args):
    """What the method ``name`` says, checked against its route."""
    route = system.analysis_routes()[name]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(system, name)(*args)
    except NotImplementedError as refused:
        assert route.route == "refused", name
        assert route.reason == str(refused), name
        return True
    assert route.route in ("exact", "numerical"), name
    return False


@pytest.mark.parametrize("kind", EVENTS)
def test_a_tree_s_and_a_network_s_routes_ask_what_the_methods_do(kind):
    event = EVENTS[kind]
    network = Network(
        {"a": ("s", "t", event), "b": ("s", "t", event)}, "s", "t"
    )
    alone = tree(event)
    refused = {ask(alone, name, args) for name, args in TREE.items()}
    refused |= {ask(network, name, args) for name, args in NET.items()}
    # Whatever is asked of a unit that is not worked out, none is.
    assert len(refused) == 1


@pytest.mark.parametrize("kind", ["some dead", "tested, at a constant rate"])
def test_a_tree_s_routes_with_a_common_cause(kind):
    system = tree(
        EVENTS[kind], ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))]
    )
    for name, args in TREE.items():
        ask(system, name, args)


def test_an_event_tree_s_routes_are_its_trees():
    refused = tree(EVENTS["a ratio and a share"])
    system = EventTree(0.1, [("relief", refused)])
    for name in ("sequence_probabilities", "outcome_frequencies"):
        assert ask(system, name, (T,))


def test_the_long_run_is_as_exact_as_its_events():
    # A tested unit whose life wears is followed on a grid.
    for kind, route in (("tested", "numerical"), ("plain", "exact")):
        routes = tree(EVENTS[kind]).analysis_routes()
        assert routes["system_failure_frequency"].route == route
