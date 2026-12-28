"""A ``RepairableRBD``'s long-run costs: the expected cost rate, with each
node's share and its actions (``expected_cost_rate``), the cost of buying
the components (``acquisition_cost``) and the total cost over a horizon,
discounted or not (``total_cost``). The methods of ``RepairableRBD`` of
those names call these.
"""

from functools import partial
from typing import (
    Collection,
    Dict,
    Hashable,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from repyability.rbd import (
    _crews,
    _long_run,
    _requirements,
    _shutdowns,
    _tied_chain,
)
from repyability.rbd._common import (
    _crew_salaries,
    _discount_rate,
    _horizons,
    _present_horizon,
    _squeeze_values,
)
from repyability.rbd._spec import _mean_cost
from repyability.rbd.results import NodeActionRates


def expected_cost_rate(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> float:
    """See ``RepairableRBD.expected_cost_rate``: this diagram's own cost
    rate and its nested diagrams' (see ``_nested_costs``)."""
    from repyability.rbd import _nested_costs

    _requirements._require_costs(rbd)
    if not rbd.has_costs:
        return 0.0  # an acquisition cost alone: no running cost
    working_nodes, broken_nodes = rbd._held_nodes(working_nodes, broken_nodes)
    nested = 0.0
    if _nested_costs.priced(rbd):
        _nested_costs.require(rbd, set(working_nodes) | set(broken_nodes))
        nested = _nested_costs.rate(rbd, working_nodes, broken_nodes)[0]
    return _own_cost_rate(rbd, working_nodes, broken_nodes) + nested


def _own_cost_rate(rbd, working_nodes, broken_nodes) -> float:
    """This diagram's own long-run cost per unit time (the nodes held
    checked): its components' and its own, not its nested diagrams'."""
    from repyability.rbd import _ccf_groups

    forced = set(working_nodes) | set(broken_nodes)
    setups = [group for group in rbd._maintenance.values() if group.setup_cost]
    if setups:
        _requirements._require_separate_setups(rbd)

    _shutdowns.require_exact(rbd)
    # The common-cause groups' chains, before their members' own values
    # (as the long run's route takes them).
    _ccf_groups._require_ccf_frequencies(rbd)
    # The shutdowns' own costs, at each shut, and the repair crews'
    # salaries, paid whatever happens.
    rate = _shutdowns.cost_rate(rbd) + _crew_salaries(rbd)
    # A call-out crew's fees and its rate while engaged, from the crews'
    # chain.
    rate += _crews._call_out_cost_rate(rbd, working_nodes, broken_nodes)

    # Production lost while the *system* is down.
    if rbd.downtime_cost_rate:
        unavailability = rbd.mean_unavailability(working_nodes, broken_nodes)
        rate += rbd.downtime_cost_rate * unavailability

    if not rbd.costs and not setups:
        return rate

    if rbd._crews_couple():
        # Held working or broken, a node needs no crew, and the others
        # have more of them: from the chain without it.
        probabilities, weights = _crews._chain_probabilities(
            rbd, working_nodes, broken_nodes
        )
        node_availability = {
            node: float(weights @ probabilities[node]) for node in rbd.nodes
        }
    else:
        node_availability = _squeeze_values(
            rbd._probabilities_with_overrides(
                rbd.node_availability(), working_nodes, broken_nodes
            )
        )
    held = working_nodes, broken_nodes
    for node in rbd.costs:
        rate += _node_cost_rate(rbd, node, node_availability[node], *held)
    # A maintenance group's set-up, at each failure and each preventive
    # replacement of a member (none is renewed early: that would have
    # been refused), a forced member making none.
    for group in setups:
        rate += group.setup_cost * sum(
            sum(_node_actions(rbd, node, node_availability[node], *held))
            for node in group.members
            if node not in forced
        )
    return rate


def _node_cost_rate(
    rbd, node, availability: float, working=(), broken=()
) -> float:
    """A component's own running cost per unit time, in the long run:
    its corrective, preventive and inspection actions, and its own
    downtime (``availability`` its long-run availability), with the nodes
    ``working`` and ``broken`` held. A node held never changes state, so it
    incurs no actions."""
    forced = node in working or node in broken
    node_costs = rbd.costs.get(node, {})
    rate = 0.0
    # Corrective actions, charged per failure, and preventive ones.
    per_action = sum(
        _mean_cost(node_costs[key])
        for key in rbd.PER_FAILURE_COST_KEYS
        if key in node_costs
    )
    preventive = node_costs.get("preventive_cost")
    priced = (preventive, node_costs.get("replacement_cost")) != (None, None)
    if (per_action or priced) and not forced:
        failures, maintained = _node_actions(
            rbd, node, availability, working, broken
        )
        if node in rbd._imperfect:
            # Repaired minimally and replaced (#402): every failure is
            # charged its repair, and only the one that replaces it its
            # replacement, as in the simulation.
            cycle = _long_run._minimal_cycle_terms(rbd, node)
            replaced = (
                failures * cycle.replaced / cycle.failures
                if cycle.failures > 0.0
                else 0.0
            )
            rate += _mean_cost(node_costs.get("repair_cost", 0.0)) * failures
            rate += _mean_cost(node_costs.get("replace_cost", 0.0)) * replaced
        else:
            rate += per_action * failures
        replacing = node_costs.get("replacement_cost")
        if replacing is not None and maintained > 0.0:
            # The task that replaces a unit that the others restore only
            # partly has a price of its own.
            served = _long_run._served_cycle(rbd, node)
            replaced = maintained * served.replaced / served.tasks
            rate += _mean_cost(replacing) * replaced
            maintained -= replaced
        if preventive is not None:
            rate += _mean_cost(preventive) * maintained
    inspection = node_costs.get("inspection_cost")
    if inspection is not None and not forced:
        schedule = rbd._preventive.get(node)
        if schedule is not None and schedule.policy == "condition":
            # Inspected at each multiple of the interval at which it is
            # up (one in a repair or replacement is not).
            up = _long_run._block_cycle(rbd, node).before
            rate += _mean_cost(inspection) * up / schedule.interval
        else:
            # One test per interval, but those that fall in a repair,
            # which are not done.
            unit = _requirements._tested_unit(
                _long_run._shocked(rbd, node), node
            )
            tests = (
                1.0 / rbd._inspection[node].interval
                if unit is None
                else unit.long_run.inspections
            )
            rate += _mean_cost(inspection) * tests
    # Optional cost of *this component* being down, whether or not the
    # system as a whole is.
    downtime_cost = node_costs.get("downtime_cost", 0.0)
    if downtime_cost:
        rate += downtime_cost * (1.0 - availability)
    return rate


def _node_actions(
    rbd, node, availability: float, working=(), broken=()
) -> Tuple[float, float]:
    """A component's corrective and preventive actions per unit time,
    in the long run (``availability`` its long-run availability), with the
    nodes ``working`` and ``broken`` held."""
    if rbd._crews_couple() and _tied_chain.group_of(rbd, node) is not None:
        return _crews._crew_failures(rbd, node, working, broken), 0.0
    if rbd._crews_couple() and not _crews._markov(rbd, node):
        # Waiting for a crew, as while repaired, it cannot fail: it
        # fails at its constant rate while it is up. (A Markov component
        # takes no crew: its own chain's, below.)
        return _crews._crew_failure_rate(rbd, node) * availability, 0.0
    if node in rbd._standby:
        # Each of its units' failures is a repair.
        return (
            _long_run._standby_long_run(rbd, node).unit_failure_frequency,
            0.0,
        )
    failures, maintained, _ = _long_run._node_frequencies(rbd, node)
    # A shut that stands it still stops its own process for its windows.
    share = _shutdowns.running_share(rbd, node)
    return failures * share, maintained * share


def node_action_rates(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> Dict[Hashable, NodeActionRates]:
    """See ``RepairableRBD.node_action_rates``."""
    from repyability.rbd import _ccf_groups
    from repyability.rbd.repairable_rbd import RepairableRBD

    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    _shutdowns.require_exact(rbd)
    _ccf_groups._require_ccf_frequencies(rbd)
    coupled = rbd._crews_couple()
    if coupled:
        probabilities, weights = _crews._chain_probabilities(
            rbd, working, broken
        )
        availability = {
            node: float(weights @ probabilities[node])
            for node in rbd.components
        }
    else:
        availability = _squeeze_values(
            rbd._probabilities_with_overrides(
                rbd.node_availability(), working, broken
            )
        )
    out: Dict[Hashable, NodeActionRates] = {}
    for node, component in rbd.components.items():
        if node in working or node in broken:
            # Held, it never changes state: no actions.
            out[node] = NodeActionRates(0.0, 0.0)
            continue
        if coupled and isinstance(component, RepairableRBD):
            # A nested RBD has crews of its own: its own frequencies.
            failures, maintained, _ = _long_run._node_frequencies(rbd, node)
        else:
            failures, maintained = _node_actions(
                rbd, node, availability[node], working, broken
            )
        out[node] = NodeActionRates(float(failures), float(maintained))
    return out


def acquisition_cost(rbd) -> float:
    """See ``RepairableRBD.acquisition_cost``: the components', and each
    nested diagram's (see ``_nested_costs.acquisitions``)."""
    from repyability.rbd import _nested_costs

    return float(sum(_nested_costs.acquisitions(rbd).values()))


def total_cost(
    rbd,
    horizon,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    *,
    discount_rate: float,
) -> Union[float, np.ndarray]:
    """See ``RepairableRBD.total_cost``."""
    _requirements._require_costs(rbd)
    if rbd._upgrades:
        # Its long-run rate is the one once upgraded, which the horizon
        # from 0 (and the upgrade's capital cost) is not.
        _requirements._require_no_plans(rbd)
    rate = _discount_rate(discount_rate)
    present = _present_horizon(
        _horizons(horizon, rate), rate, partial(_requirements._mean_lives, rbd)
    )
    total = rbd.acquisition_cost + present * rbd.expected_cost_rate(
        working_nodes, broken_nodes
    )
    return float(total) if np.ndim(total) == 0 else total
