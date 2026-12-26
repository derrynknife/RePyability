"""How sure a repaired network's availability is, from what is known of the
models of its links and nodes: how often each fails, how long it takes to
repair and to test.

The models are drawn as a diagram's are (``_repairable_uncertainty``), a
repaired element's by role (its ``"reliability"``, its ``"repairability"``,
its ``"inspection.duration"``), and one that is not repaired as a life. Each
draw's network is the network with those models over the decision diagram it
has already, which does not depend on them, and its availability is worked
out as the network's own is, the curves of the elements that no draw changes
built once.
"""

import copy
from typing import Any, Dict, Hashable, Optional

import numpy as np

from repyability.rbd import _curves
from repyability.rbd import _repairable_uncertainty as drawn
from repyability.rbd import routes
from repyability.rbd._mission_uncertainty import Models
from repyability.rbd._units import stamp_unit
from repyability.rbd.results import UncertaintyResult

#: The quantities, by the name of their method.
QUANTITIES = (
    "point_availability",
    "mission_availability",
    "mean_availability",
)


def of_network(net) -> Models:
    """The models of a repaired ``net``work's elements (see ``Models``)."""
    repaired = net._repaired
    specs = repaired._init_args["components"]
    return Models(
        {
            name: specs.get(name, {"reliability": model})
            for name, model in net.models.items()
        },
        given_lives=repaired._given_lives,
    )


def with_models(net, changed: Dict[Hashable, dict]):
    """The network with the elements' specs that a draw ``changed``, over
    the same decision diagram."""
    made = copy.copy(net)
    made.models = {
        **net.models,
        **{
            name: (
                spec
                if name in net._repaired.components
                # (An element that is not repaired has its life alone.)
                else spec["reliability"]
            )
            for name, spec in changed.items()
        },
    }
    made._repaired = net._structured(made.models)
    made._repaired._curve_keep = _curves._kept_for(
        net._repaired, made._repaired
    )
    return made


def availability_range(
    net,
    of: str,
    x,
    uncertain: Optional[Dict[Hashable, Any]],
    n_draws: int,
    seed,
    sampling: str,
) -> UncertaintyResult:
    """The network's ``of`` (one of ``QUANTITIES``) at ``x`` over draws of
    its elements' ``uncertain`` models."""
    net._refuse_repaired(f"{of}_uncertainty")

    def value(network) -> Any:
        return getattr(network, of)(
            *(() if of == "mean_availability" else [x])
        )

    # Every draw shares the curves of the elements it leaves as they are.
    with net._repaired._keeping_curves():
        # The network's own value first: what it refuses, every draw would.
        nominal = value(net)
        changes, band = of_network(net).draws(
            uncertain, n_draws, seed, sampling
        )
        samples = [
            value(with_models(net, changed["components"]))
            for changed in changes
        ]
    return stamp_unit(
        UncertaintyResult(np.array(samples), nominal, n_draws, band), net.unit
    )


def route(net, of: str, own: routes.AnalysisRoute) -> routes.AnalysisRoute:
    """How the range of ``of`` is worked out, whose ``own`` route is
    given: refused where that is."""
    if own.route == routes.REFUSED:
        return own
    ranged, _ = drawn.route_notes(of_network(net))
    return routes.AnalysisRoute(
        routes.SIMULATED,
        "The links' and nodes' models drawn from their uncertainty, and "
        f"each draw's {of} worked out as the network's own ({own.route})."
        + ranged,
    )
