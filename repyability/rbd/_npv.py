"""The expected net present value of running a ``RepairableRBD`` over a
horizon (``RepairableRBD.expected_npv``): the costs of
``_windows.expected_cost``, discounted at their exact times, less the
present value of a steady value earned while the system works, the
integral of ``exp(-r t) A(t)`` from its point availability ``A``.
"""

import math
from functools import partial
from typing import Any, Collection, Dict, Hashable, List, Optional

import numpy as np

from repyability.rbd import (
    _curves,
    _duty,
    _nested_costs,
    _requirements,
    _shutdowns,
    _tied_chain,
    _windows,
)
from repyability.rbd._common import (
    _discount_rate,
    _present_horizon,
)
from repyability.rbd._tally import _CATEGORIES
from repyability.rbd.results import ExpectedNPV
from repyability.utils import checks
from repyability.value import _escalation as _money
from repyability.value._escalation import STREAMS as _STREAMS  # noqa: F401
from repyability.value._escalation import inflation as _inflation
from repyability.value.value_schedule import ValueSchedule, value_of


def _escalation(rbd, escalation) -> Dict[Any, float]:
    """``escalation`` checked for ``rbd``'s components."""
    return _money.escalation(rbd.components, escalation)


def own_terms(
    rbd, horizon: float, salvage, escalation, retire_at, nodes: bool = False
):
    """``salvage``, ``escalation`` and ``retire_at`` with the components'
    own (their spec's or plan's ``"salvage"``, ``"escalation"`` and
    ``"retire_at"``) added where the arguments leave them out: a salvage
    or growth given for a node in the arguments is the node's. A unit's
    retirement before the horizon retires the diagram when it is its only
    component; in a diagram of several it is that unit's own retirement
    (``{node: t}``, as ``expected_npv`` takes it) with ``nodes``, and is
    refused without (the simulated runs)."""
    own = getattr(rbd, "_valuation", {})
    if not own:
        return salvage, escalation, retire_at
    salvages = {n: v["salvage"] for n, v in own.items() if "salvage" in v}
    if salvages:
        if salvage is None:
            salvage = salvages
        elif isinstance(salvage, dict):
            salvage = {**salvages, **salvage}
        else:
            salvage = {None: salvage, **salvages}
    growths = {n: v["escalation"] for n, v in own.items() if "escalation" in v}
    if growths and (escalation is None or isinstance(escalation, dict)):
        escalation = {**growths, **(escalation or {})}
    retiring = {n: v["retire_at"] for n, v in own.items() if "retire_at" in v}
    if retiring and (retire_at is None or isinstance(retire_at, dict)):
        node, at = next(iter(retiring.items()))
        if len(rbd.components) > 1:
            if not nodes:
                raise NotImplementedError(
                    f"Component {node!r} retires at {at:g}, and retiring "
                    "one unit of a diagram of several is not built for "
                    "the simulated runs, plan_vs_actual, value_now or "
                    "next_actions yet: value it "
                    "with expected_npv (which retires the unit alone), or "
                    "give the valuation's retire_at to retire the whole "
                    "system."
                )
            retire_at = {
                **{n: t for n, t in retiring.items() if t < horizon},
                **(retire_at or {}),
            } or None
        elif retire_at is None and at < horizon:
            retire_at = at
    return salvage, escalation, retire_at


def check_own_retirements(rbd) -> None:
    """Refuse, as ``expected_npv`` would, a unit's own retirement that
    it cannot value alone (see ``_require_independent``)."""
    retire_at = own_terms(rbd, math.inf, None, None, None, nodes=True)[2]
    if isinstance(retire_at, dict):
        _require_independent(rbd, retire_at, set(), set())


def own_escalation(rbd, escalation):
    """``escalation`` with each component's own growth added where it
    names none for the component (see ``own_terms``)."""
    return own_terms(rbd, math.inf, None, escalation, None)[1]


def own_end(rbd, horizon: float, money):
    """Where a valuation of runs ends, and what it credits there, from
    the components' own ``"retire_at"`` and ``"salvage"`` (see
    ``own_terms``): ``(stop, present, nominal, retired)``, the runs' end
    (the retirement, or the horizon), the salvage credited then,
    discounted and not, and whether the plan retires before the
    horizon. Every run credits the same: a salvage given as a
    number is worth that whatever happened. A salvage by age, which
    depends on each run's unit in service, is credited run by run
    (``own_salvage_by_age``, ``_npv_runs.priced_chunk``) and left out
    here, as is a nested diagram's components' own salvage
    (``_npv_runs._credit_nested``)."""
    salvage, _, retire_at = own_terms(rbd, horizon, None, None, None)
    stop = _retirement(retire_at, horizon)
    given = salvage if isinstance(salvage, dict) else {}
    for node, worth in given.items():
        if callable(worth):
            _require_age_known(rbd, node)
    if isinstance(salvage, dict):
        salvage = {n: w for n, w in salvage.items() if not callable(w)}
    credits = _salvage(rbd, salvage, stop, None, set())
    total = float(sum(credits.values()))
    growth = money.growth("salvage")
    present = math.exp(-(money.rate - growth) * stop) * total
    nominal = (math.exp(growth * stop) if growth else 1.0) * total
    return stop, present, nominal, stop < horizon


def own_salvage_by_age(rbd) -> Dict[Any, Any]:
    """Each component's own salvage by age (a function of the age of its
    unit in service), which the simulated runs credit run by run."""
    salvage = own_terms(rbd, math.inf, None, None, None)[0]
    if not isinstance(salvage, dict):
        return {}
    return {node: worth for node, worth in salvage.items() if callable(worth)}


def _require_age_known(rbd, node) -> None:
    """Refuse a salvage by age in the simulated runs for a unit whose age
    at the end is no number of a run. Every unit has one but a unit
    repaired by a fitted ARI process, which takes off its intensity and
    keeps no virtual age. (What the age is for the rest is the Python
    loop's ``_event_loop._end_ages``: a virtual age, in operating time on
    a duty plan; a unit failed unseen by its tests is down, and credited
    nothing; a group's units each by its own.)"""
    imperfect = rbd._imperfect.get(node)
    process = None if imperfect is None else imperfect.process
    if process is not None and np.isnan(process.states(age=[0.0]).age[0]):
        raise NotImplementedError(
            f"Component {node!r} has a salvage by age, and is repaired by "
            "a fitted ARI process, which reduces its intensity and keeps "
            "no virtual age, so the age of its unit at the end is no "
            "number: give its salvage as a number."
        )


def _number(value, name: str, strict: bool) -> float:
    number = checks.number_or_nan(value)
    low = number > 0.0 if strict else number >= 0.0
    if not (math.isfinite(number) and low):
        what = "more than 0" if strict else "at least 0"
        raise ValueError(
            f"{name} must be a finite number, {what}; got {value!r}."
        )
    return number


class Money:
    """How amounts are valued, checked from the arguments the NPV methods
    share: the rate given (``given_rate``) and the one amounts are
    discounted at (``rate``, with the inflation of real rates), the value
    earned (a number, ``worth``, or a ``schedule``), each stream's growth
    (``growth``), and whether anything is earned (``earns``).

    In real terms with inflation every amount is made nominal: the rate
    and every stream's growth take the inflation too, which leaves the
    present values as they are."""

    def __init__(
        self,
        rbd,
        discount_rate,
        value_rate,
        escalation=None,
        rates: str = "nominal",
        inflation=None,
    ):
        self.given_rate = _discount_rate(discount_rate)
        value = value_of(value_rate)
        self.schedule: Optional[ValueSchedule] = (
            value if isinstance(value, ValueSchedule) else None
        )
        self.worth = 0.0 if self.schedule is not None else float(value)
        self.escalation = _escalation(rbd, escalation)
        self.basis = rates
        self.lift = _inflation(inflation, rates)
        self.inflation = None if inflation is None else self.lift
        self.rate = self.given_rate + self.lift
        self.earns = (
            bool(self.worth)
            if self.schedule is None
            else any(self.schedule.rates)
        )

    @classmethod
    def net(cls, rbd, rate: float, escalation=None) -> "Money":
        """Costs alone (nothing earned), at the net rate per unit time of a
        discount and an escalation of every cost: below 0 where the costs
        grow faster than they are discounted."""
        money = cls(rbd, max(rate, 0.0), 0.0, escalation)
        money.rate = rate
        return money

    def growth(self, *keys) -> float:
        """The growth of a stream, by the first of ``keys`` named."""
        return _money.growth(self.escalation, self.lift, *keys)

    def steps(self, stop: float):
        """The value earned as steps before ``stop``: their starts, ends
        and rates (one step of ``worth`` for a single rate)."""
        if self.schedule is None:
            return np.array([0.0]), np.array([stop]), np.array([self.worth])
        return self.schedule.steps(stop)

    @property
    def value_rate(self) -> float:
        """The single rate earned (NaN with a schedule)."""
        return self.worth if self.schedule is None else math.nan

    def stated(self) -> Dict[str, Any]:
        """The basis a result states."""
        return dict(
            rate_basis=self.basis,
            inflation=self.inflation,
            escalation=dict(self.escalation),
            value_schedule=self.schedule,
        )


def _period_ends(periods, horizon: float) -> np.ndarray:
    """The ends of the periods of the cash-flow table: ``periods`` equal
    ones if a whole number, else the increasing ends given, the last the
    horizon."""
    if periods is None:
        return np.array([horizon])
    if checks.is_number(periods):
        count = float(periods)
        if count != int(count) or count < 1:
            raise ValueError(
                "periods must be a whole number of periods, at least 1, "
                f"or the ends of the periods; got {periods!r}."
            )
        return np.linspace(0.0, horizon, int(count) + 1)[1:]
    ends = checks.real_array(periods, "periods").ravel().astype(float)
    ok = (
        ends.size > 0
        and bool(np.all(np.isfinite(ends)))
        and ends[0] > 0.0
        and bool(np.all(np.diff(ends) > 0.0))
        and math.isclose(ends[-1], horizon, rel_tol=1e-12)
    )
    if not ok:
        raise ValueError(
            "periods, given as the ends of the periods, must be increasing "
            f"and positive, the last the horizon ({horizon:g}); got "
            f"{periods!r}."
        )
    ends[-1] = horizon
    return ends


def _retirement(retire_at, horizon: float) -> float:
    """When the plan ends: the horizon, or ``retire_at`` (checked: more
    than 0 and no later than the horizon), the time the system is
    retired at."""
    if retire_at is None:
        return horizon
    stop = _number(retire_at, "retire_at", strict=True)
    if math.isclose(stop, horizon, rel_tol=1e-12):
        return horizon
    if stop > horizon:
        raise ValueError(
            f"retire_at ({stop:g}) is past the horizon ({horizon:g}), "
            "where the valuation ends anyway: leave it out, or value a "
            "longer horizon."
        )
    return stop


def _salvage(rbd, salvage, at: float, state, forced) -> Dict[Any, float]:
    """The expected salvage credited at ``at`` (the retirement, or the
    horizon), undiscounted, by component (None: the system's):
    ``salvage`` checked, a number (the system's) or a dict of a number,
    or a function of the age of the unit in service (see
    ``_salvage_by_age``), for each component, and for None the
    system's."""
    if salvage is None:
        return {}
    given = salvage if isinstance(salvage, dict) else {None: salvage}
    out: Dict[Any, float] = {}
    for component, worth in given.items():
        if component is not None and component not in rbd.components:
            raise _requirements._not_a_component(rbd, component, "salvage")
        whose = "the system" if component is None else f"{component!r}"
        if callable(worth):
            if component is None:
                raise ValueError(
                    "The system's salvage must be a number: a salvage by "
                    "age is a component's, of the age of its unit in "
                    "service ({component: function})."
                )
            out[component] = _salvage_by_age(
                rbd, component, worth, at, state, forced
            )
            continue
        number = checks.number_or_nan(worth)
        if not math.isfinite(number):
            raise ValueError(
                f"The salvage of {whose} must be a finite number (what it "
                "is worth at the end; negative for a cost of disposal), or "
                "for a component a function of the age of its unit in "
                f"service; got {worth!r}."
            )
        out[component] = number
    return out


#: The cells the time to the end is cut into for a salvage by age.
_AGE_CELLS = 4000


def _salvage_by_age(rbd, node, worth, at: float, state, forced) -> float:
    """The expected salvage of a component at ``at``, ``worth(age)`` of
    the unit in service then if it is up (a unit down then, in a repair,
    is credited nothing): from the age of the unit in service, which is
    the time since it was put in, at 0 (never failed since: ``R(at)``) or
    at the end of a repair (the expected units put in over each cell of
    the time, from the component's expected failures and its repair
    time, each still up with probability ``R(age)``), and in operating time
    if it has a duty (``_duty.share_of``).

    That is a plain unit's, from new: one with a schedule, tests,
    imperfect repair, a group, crews to wait for or a state at 0 has no
    such age here, and is refused, asking for a number."""
    from repyability.rbd._block_replacement import _Duration
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD  # noqa

    states = _curves._states(rbd, state, forced)
    plain = (
        _curves._plain_unit(rbd, node)
        and type(rbd.components[node]).__name__ == "NonRepairable"
        and node not in forced
        and node not in (states or {})
        and not rbd._crews_couple()
        and not any(node in group.members for group in rbd._joint_groups)
        and not _shutdowns.holding(rbd, node)
    )
    if not plain:
        raise NotImplementedError(
            f"Component {node!r}: a salvage by age needs the age of the "
            "unit in service at the end, which is worked out for a plain "
            "component from new (no maintenance, upgrade, tests, "
            "imperfect repair, standby, group, shutdown, crews to wait "
            "for or state at 0): give its salvage as a number."
        )
    component = rbd.components[node]
    curve = _curves._unit_curve(rbd, node, at, counts=True)
    edges = np.linspace(0.0, at, _AGE_CELLS + 1)
    middle = 0.5 * (edges[1:] + edges[:-1])
    failing = np.diff(curve.events(edges)["failures"])
    # The units put into service by each edge: those failed in each cell
    # (at its middle) whose repair is over by then.
    repair = _Duration(component.time_to_replace, "repair", node)
    since = edges[:, None] - middle[None, :]
    done = np.where(since > 0.0, repair.cdf(np.maximum(since, 0.0)), 0.0)
    put_in = np.diff(done @ failing)
    ages = np.concatenate(([at], at - middle))
    weights = np.concatenate(([1.0], put_in))
    alive = np.clip(
        np.asarray(component.reliability.sf(ages), float), 0.0, 1.0
    )
    values = np.asarray(worth(ages * _duty.share_of(rbd, node)), dtype=float)
    if values.shape != ages.shape or not np.all(np.isfinite(values)):
        raise ValueError(
            f"The salvage of {node!r} by age must take an array of ages "
            "and return a finite value for each."
        )
    return float(np.sum(values * alive * weights))


def _uptime(rbd, ends, rate, working, broken, method, state) -> np.ndarray:
    """The integral from 0 to each of ``ends`` of ``exp(-rate t)`` times
    the system's point availability."""
    states = _curves._states(rbd, state, working | broken)
    horizon = float(ends.max())
    system_at, pieces, crew = _windows._system_at(
        rbd, horizon, working, broken, method, states
    )
    if crew is not None and not crew.nested and not rate:
        return np.asarray(crew.integral(ends), dtype=float)
    return _windows._integrated(
        rbd, system_at, pieces, ends, horizon, rate=rate
    )


def expected_npv(
    rbd,
    horizon,
    *,
    discount_rate: float,
    value_rate: float,
    periods,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
    method: str,
    state,
    retire_at=None,
    salvage=None,
    rate_sensitivity: bool = False,
    escalation=None,
    rates: str = "nominal",
    inflation=None,
    retired=None,
    begun: Optional[Dict[Any, float]] = None,
    shift: Any = 0.0,
) -> ExpectedNPV:
    """See ``RepairableRBD.expected_npv``. The work a component is down for
    at 0 (``state``) began, and was charged, before then: ``begun`` is what
    the work that begins at 0 itself costs, by component (None: the
    system's) and category, which falls in the first period. ``shift`` is
    how far from each period's end its values are worked out to (see
    ``_plan_actual._shift``)."""
    if not isinstance(rate_sensitivity, (bool, np.bool_)):
        raise TypeError(
            "rate_sensitivity must be True or False (whether to work out "
            f"the NPV's derivative in the discount rate); got "
            f"{rate_sensitivity!r}."
        )
    horizon = _number(horizon, "horizon", strict=True)
    salvage, escalation, retire_at = own_terms(
        rbd, horizon, salvage, escalation, retire_at, nodes=True
    )
    if isinstance(retire_at, dict):
        return _retiring_units(
            rbd,
            horizon,
            discount_rate=discount_rate,
            value_rate=value_rate,
            periods=periods,
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            state=state,
            retire_at=retire_at,
            retired=retired,
            salvage=salvage,
            rate_sensitivity=rate_sensitivity,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
        )
    if retired is not None:
        raise ValueError(
            "retired says what each unit retired by retire_at={node: t} "
            "becomes; give it with such a retire_at."
        )
    money = Money(rbd, discount_rate, value_rate, escalation, rates, inflation)
    given_rate, rate, schedule = money.given_rate, money.rate, money.schedule
    growth, earns = money.growth, money.earns
    table_ends = _period_ends(periods, horizon)
    # Retired before the horizon, nothing is earned or spent after: every
    # value is worked out to the retirement, and stays there.
    stop = _retirement(retire_at, horizon)
    ends = np.minimum(table_ends, stop) + shift
    if not earns:
        _requirements._require_costs(rbd)
    method = checks.structure_method(method)
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    starts = np.concatenate(([0.0], table_ends[:-1]))
    credits = _salvage(rbd, salvage, stop, state, working | broken)

    present_cells: Dict[Any, Any] = {}
    nominal_cells: Dict[Any, Any] = {}
    systems: Dict[str, Any] = {}
    worth = money.worth
    value_growth = growth("value")
    with rbd._sharing_curves():

        def earned(effective: float) -> np.ndarray:
            """The value earned to each end, each amount at ``t`` times
            ``exp(-effective t)``: a steady rate's, or each step's."""
            if schedule is None:
                return worth * _uptime(
                    rbd, ends, effective, working, broken, method, state
                )
            starts, stops, step_rates = schedule.steps(ends[-1])
            knots = np.unique(np.concatenate([ends, starts[1:]]))
            found = dict(
                zip(
                    knots.tolist(),
                    _uptime(
                        rbd, knots, effective, working, broken, method, state
                    ).tolist(),
                )
            )
            found[0.0] = 0.0
            out = np.zeros(len(ends))
            for a, b, step in zip(starts, stops, step_rates):
                if step:
                    upper = np.minimum(ends, b)
                    lower = np.minimum(ends, a)
                    out += step * np.array(
                        [found[u] - found[w] for u, w in zip(upper, lower)]
                    )
            return out

        if rbd.has_costs:
            # The costs, cumulative at each period's end, by component
            # and category; discounted at their exact times, and not:
            # each at its stream's growth, worked out once for each rate
            # less a growth (a growth above the rate is a rate below 0,
            # valid over a horizon).
            found_at: Dict[float, Any] = {}
            # The costs from new at each set of times, which every rate
            # discounts (see ``_windows._discounted_cost``).
            undiscounted: Dict[Any, Any] = {}
            nested = _nested_costs.priced(rbd)
            if nested:
                _nested_costs.require(rbd, working | broken)
                _nested_costs.require_unvalued(rbd)
                nested_states = _curves._states(rbd, state, working | broken)

            def costs_at(effective: float):
                # This diagram's own costs (its system's in ``by_category``)
                # and, in the cells, its nested diagrams' by label.
                if effective not in found_at:
                    cells: Dict[Any, Any] = {}
                    if effective >= 0.0:
                        got = _windows._own_cost(
                            rbd,
                            ends,
                            working,
                            broken,
                            method,
                            state,
                            discount_rate=effective,
                            cells=cells,
                            undiscounted=undiscounted,
                        )
                    else:
                        got = _windows._discounted_cost(
                            rbd,
                            ends,
                            effective,
                            working,
                            broken,
                            method,
                            state,
                            cells,
                            undiscounted=undiscounted,
                        )
                    if nested:
                        for (
                            category,
                            label,
                            values,
                        ) in _nested_costs.window_parts(
                            rbd,
                            ends,
                            effective,
                            working,
                            broken,
                            nested_states,
                        ):
                            cell = (label, category)
                            cells[cell] = cells.get(cell, 0.0) + values
                    found_at[effective] = (got, cells)
                return found_at[effective]

            for node, category in costs_at(rate)[1]:
                g = growth(_nested_costs.owner(rbd, node), category)
                present_cells[(node, category)] = costs_at(rate - g)[1][
                    (node, category)
                ]
                nominal_cells[(node, category)] = costs_at(-g)[1][
                    (node, category)
                ]
            # The system's downtime, a group's set-up, a shutdown's and
            # the repair crews' costs are no component's.
            for category in ("system_downtime", "setup", "shutdown", "crews"):
                g = growth(category)
                a = np.atleast_1d(costs_at(rate - g)[0].by_category[category])
                if np.any(a):
                    systems[category] = (
                        a,
                        np.atleast_1d(costs_at(-g)[0].by_category[category]),
                    )
        elif rate:
            _present_horizon(
                np.array([horizon]),
                rate,
                partial(_requirements._mean_lives, rbd),
            )
        # (After the costs, whose curves count events too, and serve it.)
        if earns:
            up_present = earned(rate - value_growth)
            up_nominal = (
                earned(-value_growth) if rate or value_growth else up_present
            )
        else:
            up_present = up_nominal = np.zeros(len(ends))
    for (node, category), price in (begun or {}).items():
        if node is None:
            present, nominal = systems.get(category, (0.0, 0.0))
            systems[category] = (present + price, nominal + price)
        else:
            for cells in (present_cells, nominal_cells):
                cells[(node, category)] = (
                    cells.get((node, category), 0.0) + price
                )

    def increments(cumulative) -> np.ndarray:
        cumulative = np.broadcast_to(
            np.asarray(cumulative, dtype=float), (len(ends),)
        )
        return np.diff(np.concatenate(([0.0], cumulative)))

    rows: List[Dict[str, Any]] = []
    cost_by_category: Dict[str, float] = {}
    cost_by_component: Dict[Hashable, float] = {}

    def add(category, component, present, nominal) -> None:
        present, nominal = increments(present), increments(nominal)
        sign = 1.0 if category in ("value", "salvage") else -1.0
        for k in range(len(ends)):
            if present[k] == 0.0 and nominal[k] == 0.0:
                continue
            rows.append(
                {
                    "period": k + 1,
                    "start": float(starts[k]),
                    "end": float(table_ends[k]),
                    "category": category,
                    "component": component,
                    "present_value": sign * float(present[k]),
                    "undiscounted": sign * float(nominal[k]),
                }
            )
        if category not in ("value", "salvage"):
            total = float(present.sum())
            cost_by_category[category] = (
                cost_by_category.get(category, 0.0) + total
            )
            if component is not None:
                cost_by_component[component] = (
                    cost_by_component.get(component, 0.0) + total
                )

    for node, price in _nested_costs.acquisitions(rbd).items():
        if price:
            # Paid at the start: all of it in the first period.
            paid = np.full(len(ends), float(price))
            add("acquisition", node, paid, paid)
    for (node, category), values in present_cells.items():
        add(category, node, values, nominal_cells[(node, category)])
    for category, (present, nominal) in systems.items():
        add(category, None, present, nominal)
    add("value", None, up_present, up_nominal)
    # The salvage, credited at the retirement (or the horizon): in the
    # period it falls in.
    paid = table_ends >= stop
    salvage_growth = growth("salvage")
    worth_now = math.exp(-(rate - salvage_growth) * stop)
    grown = math.exp(salvage_growth * stop) if salvage_growth else 1.0
    for component, amount in credits.items():
        if amount:
            add(
                "salvage",
                component,
                worth_now * amount * paid,
                grown * amount * paid,
            )
    order = {
        name: i
        for i, name in enumerate(("acquisition",) + _CATEGORIES + ("salvage",))
    }
    rows.sort(
        key=lambda r: (
            r["period"],
            order.get(r["category"], len(order)),
            str(r["component"]),
        )
    )

    value = float(up_present[-1])
    cost = float(sum(cost_by_category.values()))
    undiscounted_value = float(up_nominal[-1])
    undiscounted_cost = float(
        -sum(
            r["undiscounted"]
            for r in rows
            if r["category"] not in ("value", "salvage")
        )
    )
    undiscounted_salvage = grown * float(sum(credits.values()))
    salvaged = worth_now * float(sum(credits.values()))
    result = ExpectedNPV(
        horizon=horizon,
        discount_rate=given_rate,
        value_rate=money.value_rate,
        npv=value - cost + salvaged,
        value=value,
        cost=cost,
        eac=0.0,
        undiscounted_npv=(
            undiscounted_value - undiscounted_cost + undiscounted_salvage
        ),
        undiscounted_value=undiscounted_value,
        undiscounted_cost=undiscounted_cost,
        cost_by_category=cost_by_category,
        cost_by_component=cost_by_component,
        period_ends=[float(x) for x in table_ends],
        cash_flows=rows,
        salvage=salvaged,
        undiscounted_salvage=undiscounted_salvage,
        retire_at=None if retire_at is None else stop,
        **money.stated(),
    )
    result.eac = cost / result.annuity_factor
    if rate_sensitivity:

        def npv_at(r: float) -> float:
            return expected_npv(
                rbd,
                horizon,
                discount_rate=r,
                value_rate=value_rate,
                periods=None,
                working_nodes=working_nodes,
                broken_nodes=broken_nodes,
                method=method,
                state=state,
                retire_at=retire_at,
                salvage=salvage,
                escalation=escalation,
                rates=rates,
                inflation=inflation,
            ).npv

        result.rate_sensitivity, result.rate_sensitivity_error = (
            _rate_derivative(npv_at, given_rate, result.npv, stop)
        )
    return result


#: What a unit retired alone (``retire_at={node: t}``) is taken as from
#: its retirement: down for good, its paths lost (the default, which never
#: invents availability), or always working, a junction.
RETIRED = ("failed", "junction")


def _retired_as(rbd, retire_at: dict, retired, horizon: float):
    """The units retired alone, checked: ``{node: (t, how)}``, each a
    component retired at ``t`` (from 0 to the horizon; at the horizon
    it changes nothing and is left out) as ``how`` (see ``RETIRED``)."""
    out: Dict[Any, Any] = {}
    if retired is not None and not isinstance(retired, (str, dict)):
        raise TypeError(
            "retired is 'failed' or 'junction', or a dict of one for each "
            f"node retired; got {retired!r}."
        )
    for node, at in retire_at.items():
        _requirements._require_component(rbd, node, "retire_at")
        t = _number(at, f"The retirement of {node!r}", strict=False)
        if t > horizon and not math.isclose(t, horizon, rel_tol=1e-12):
            raise ValueError(
                f"Component {node!r} retires at {t:g}, past the horizon "
                f"({horizon:g}): leave it out, or value a longer horizon."
            )
        how = retired.get(node) if isinstance(retired, dict) else retired
        how = "failed" if how is None else how
        checks.one_of(f"How {node!r} is retired", how, RETIRED)
        if t < horizon and not math.isclose(t, horizon, rel_tol=1e-12):
            out[node] = (t, how)
    if isinstance(retired, dict):
        for node in retired:
            if node not in retire_at:
                raise ValueError(
                    f"retired names {node!r}, which retire_at does not "
                    "retire."
                )
    return out


def _require_independent(rbd, nodes, working, broken) -> None:
    """Refuse a unit retired alone that the others depend on beyond the
    structure (repair crews, a maintenance group, a common cause, a
    dependency that stops or fails them, a shutdown): its retirement
    would change their own values, which the valuation, which holds it
    from its retirement, takes as unchanged."""
    for node in nodes:
        why = None
        if node in working or node in broken:
            why = "is held working or broken already"
        elif rbd._crews_couple():
            why = "shares the repair crews with the other units"
        elif node in rbd._member_group:
            why = "is in a maintenance group"
        elif any(node in group.members for group in rbd.ccf_groups):
            why = "is in a common-cause group"
        elif _tied_chain.group_of(rbd, node) is not None:
            why = "is tied to others by dependencies"
        elif _shutdowns.holding(rbd, node):
            why = "is worked on at the site's shutdowns"
        if why is not None:
            raise NotImplementedError(
                f"Component {node!r} retires alone, and {why}: its "
                "retirement would change the other units' own values, "
                "which are not followed past it yet. Give the valuation's "
                "retire_at to retire the whole system, or leave it in."
            )


def _retiring_units(
    rbd,
    horizon: float,
    *,
    discount_rate,
    value_rate,
    periods,
    working_nodes,
    broken_nodes,
    method,
    state,
    retire_at: dict,
    retired,
    salvage,
    rate_sensitivity: bool,
    escalation,
    rates: str,
    inflation,
) -> ExpectedNPV:
    """``expected_npv`` with units retired alone (``retire_at={node:
    t}``). Between one retirement and the next the system is the diagram
    with the units retired so far held (broken, or working as junctions,
    ``retired``): each unit is independent of the others (crews, groups,
    common causes and shutdowns refused), so the others' own values are
    the diagram's, and what changes is the system's (its value earned,
    its downtime) and the retired unit's own costs, which stop. Each
    stretch's flows are its held diagram's (``expected_npv`` on the
    periods cut at the retirements), the retired units' own rows left
    out after them (their acquisition kept); each retired unit's salvage
    is credited at its retirement, the others' at the horizon."""
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    units = _retired_as(rbd, retire_at, retired, horizon)
    _require_independent(rbd, units, working, broken)
    valued = partial(
        expected_npv,
        rbd,
        horizon,
        discount_rate=discount_rate,
        value_rate=value_rate,
        method=method,
        state=state,
        retire_at=horizon,
        escalation=escalation,
        rates=rates,
        inflation=inflation,
    )
    if not units:  # all retired at the horizon: the diagram as it is
        whole = valued(
            periods=periods,
            working_nodes=working,
            broken_nodes=broken,
            salvage=salvage,
            rate_sensitivity=rate_sensitivity,
        )
        whole.retire_at, whole.retired_units = None, {}
        return whole
    money = Money(rbd, discount_rate, value_rate, escalation, rates, inflation)
    table_ends = _period_ends(periods, horizon)
    times = sorted({t for t, _ in units.values()})
    knots = np.unique(np.concatenate([table_ends, [t for t in times if t]]))
    edges = [0.0] + [t for t in times if t > 0.0] + [horizon]
    starts = np.concatenate(([0.0], table_ends[:-1]))
    cells: Dict[Any, List[float]] = {}
    for a, b in zip(edges[:-1], edges[1:]):
        held = {n for n, (t, _) in units.items() if t <= a}
        fails = {n for n in held if units[n][1] == "failed"}
        variant = valued(
            periods=[float(k) for k in knots],
            working_nodes=working | (held - fails),
            broken_nodes=broken | fails,
            salvage={},
        )
        for row in variant.cash_flows:
            end = row["end"]
            if row["category"] == "salvage" or not a < end <= b:
                continue
            if row["component"] in held and row["category"] != ("acquisition"):
                continue  # retired: its own costs stop
            q = int(np.searchsorted(table_ends, end - 1e-12 * horizon))
            key = (q, row["category"], row["component"])
            cell = cells.setdefault(key, [0.0, 0.0])
            cell[0] += row["present_value"]
            cell[1] += row["undiscounted"]
    # The salvage: a retired unit's at its retirement, the rest at the
    # horizon.
    given = dict(salvage) if isinstance(salvage, dict) else {}
    if salvage is not None and not isinstance(salvage, dict):
        given = {None: salvage}
    forced = working | broken
    growth = money.growth("salvage")
    salvaged = plain_salvage = 0.0
    for component, worth in given.items():
        at = units[component][0] if component in units else horizon
        amount = _salvage(rbd, {component: worth}, at, state, forced).get(
            component, 0.0
        )
        if not amount:
            continue
        present = math.exp(-(money.rate - growth) * at) * amount
        nominal = (math.exp(growth * at) if growth else 1.0) * amount
        q = int(np.searchsorted(table_ends, at - 1e-12 * horizon))
        cell = cells.setdefault((q, "salvage", component), [0.0, 0.0])
        cell[0] += present
        cell[1] += nominal
        salvaged += present
        plain_salvage += nominal
    rows: List[Dict[str, Any]] = []
    by_category: Dict[str, float] = {}
    by_component: Dict[Hashable, float] = {}
    value = plain_value = cost = plain_cost = 0.0
    for (q, category, component), (present, nominal) in cells.items():
        if present == 0.0 and nominal == 0.0:
            continue
        rows.append(
            {
                "period": q + 1,
                "start": float(starts[q]),
                "end": float(table_ends[q]),
                "category": category,
                "component": component,
                "present_value": present,
                "undiscounted": nominal,
            }
        )
        if category == "value":
            value += present
            plain_value += nominal
        elif category != "salvage":
            cost -= present
            plain_cost -= nominal
            by_category[category] = by_category.get(category, 0.0) - present
            if component is not None:
                by_component[component] = (
                    by_component.get(component, 0.0) - present
                )
    order = {
        name: i
        for i, name in enumerate(("acquisition",) + _CATEGORIES + ("salvage",))
    }
    rows.sort(
        key=lambda r: (
            r["period"],
            order.get(r["category"], len(order)),
            str(r["component"]),
        )
    )
    result = ExpectedNPV(
        horizon=horizon,
        discount_rate=money.given_rate,
        value_rate=money.value_rate,
        npv=value - cost + salvaged,
        value=value,
        cost=cost,
        eac=0.0,
        undiscounted_npv=plain_value - plain_cost + plain_salvage,
        undiscounted_value=plain_value,
        undiscounted_cost=plain_cost,
        cost_by_category=by_category,
        cost_by_component=by_component,
        period_ends=[float(x) for x in table_ends],
        cash_flows=rows,
        salvage=salvaged,
        undiscounted_salvage=plain_salvage,
        retired_units={
            node: {"at": float(t), "as": how}
            for node, (t, how) in units.items()
        },
        **money.stated(),
    )
    result.eac = cost / result.annuity_factor
    if rate_sensitivity:

        def npv_at(r: float) -> float:
            return _retiring_units(
                rbd,
                horizon,
                discount_rate=r,
                value_rate=value_rate,
                periods=None,
                working_nodes=working_nodes,
                broken_nodes=broken_nodes,
                method=method,
                state=state,
                retire_at=retire_at,
                retired=retired,
                salvage=salvage,
                rate_sensitivity=False,
                escalation=escalation,
                rates=rates,
                inflation=inflation,
            ).npv

        result.rate_sensitivity, result.rate_sensitivity_error = (
            _rate_derivative(npv_at, money.given_rate, result.npv, horizon)
        )
    return result


#: The step of the discount rate the NPV's derivative is differenced on,
#: times the time valued: the rate's effect on an amount at ``t`` is
#: through ``r t``, so the step is a share of ``1 / stop`` whatever the
#: unit of time.
_RATE_STEP = 1e-2


def _rate_derivative(npv_at, rate: float, base: float, stop: float):
    """The derivative of the NPV in the discount rate at ``rate``, and an
    estimate of its error: Richardson's extrapolation of differences on
    steps ``h`` and ``2 h`` (``h = _RATE_STEP / stop``), central where the
    rate stays at least 0 and one-sided (second order) from ``rate``
    otherwise; the error is a third of the two steps' difference, the
    size of the smaller step's own error, which the extrapolation
    removes the leading term of."""
    h = _RATE_STEP / stop
    if rate >= 2.0 * h:
        up1, down1 = npv_at(rate + h), npv_at(rate - h)
        up2, down2 = npv_at(rate + 2.0 * h), npv_at(rate - 2.0 * h)
        fine = (up1 - down1) / (2.0 * h)
        coarse = (up2 - down2) / (4.0 * h)
    else:
        f1, f2, f4 = (npv_at(rate + k * h) for k in (1.0, 2.0, 4.0))
        fine = (-3.0 * base + 4.0 * f1 - f2) / (2.0 * h)
        coarse = (-3.0 * base + 4.0 * f2 - f4) / (4.0 * h)
    return (4.0 * fine - coarse) / 3.0, abs(fine - coarse) / 3.0
