"""A ``RepairableRBD``'s maintenance intervals: the age-replacement and
proof-test intervals that meet a target at the lowest cost
(``optimal_replacement_intervals``, ``optimal_inspection_intervals``),
chosen from the allowed calendar every combination at a time or, past
``_MAX_COMBINATIONS``, by a local search; or from every interval there is
(``_Search``: along each component's whole range, and downhill from every
dip in it); and the diagram with given intervals (``with_intervals``). The
methods of ``RepairableRBD`` of those names call these.
"""

import dataclasses
import itertools
import math
import warnings
from typing import (
    TYPE_CHECKING,
    Callable,
    Collection,
    Hashable,
    List,
    Optional,
    Tuple,
)

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaincc

from repyability.rbd import (
    _crews,
    _discounted_long_run,
    _requirements,
    _virtual_age,
)
from repyability.rbd._block_replacement import _Duration
from repyability.rbd._common import _crew_salaries, _discount_rate
from repyability.rbd._mean_lifetime import model_breaks
from repyability.rbd._model_utils import MODEL_ERRORS, model_mean
from repyability.rbd._spec import _mean_cost
from repyability.rbd.results import (
    MaintenancePlan,
    PlanRobustness,
)
from repyability.rbd.routes import Refused
from repyability.utils import checks
from repyability.utils.roots import last_within
from repyability.utils.wrappers import outside_level

if TYPE_CHECKING:
    from repyability.rbd.repairable_rbd import RepairableRBD


#: What the interval choices say when a component can wait for a crew
#: (#184): see ``_require_interval_crews``.
_INTERVAL_CREWS = (
    "the exact long-run values the intervals are chosen by assume (the "
    "Markov chain of the repair queue has no place for scheduled "
    "maintenance or tests)",
    "Choose them as if every repair started at once, with "
    "assume_unlimited_crews=True, then simulate the plan with the crews: "
    "with_intervals(plan).cost() or .availability(), or compare() it with "
    "the schedules you have.",
)


def _objective(cost: float, availability: float, max_cost_rate) -> float:
    """What an interval choice minimises: the cost rate, or the
    unavailability when the cost rate is capped."""
    return 1.0 - availability if max_cost_rate is not None else cost


#: What an interval choice can minimise.
OBJECTIVES = ("cost", "eac", "npv")


class _Goal:
    """What an interval choice minimises in place of the long-run cost
    rate (``objective`` ``"eac"`` or ``"npv"``): the equivalent annual
    cost at a discount rate, less the value earned, or less the expected
    net present value over a horizon. A lower ``score`` is better."""

    def __init__(
        self, objective: str, rate: float, value_rate: float, horizon
    ):
        self.objective = objective
        self.rate = rate
        self.value_rate = value_rate
        self.horizon = horizon
        #: Each component's own equivalent annual cost, by its schedule.
        self._own: dict = {}

    def eac(self, plan, cost: float, availability: float) -> float:
        """``plan``'s equivalent annual cost less the value it earns,
        from its long-run ``cost`` rate and ``availability``: at rate 0,
        those themselves."""
        if self.rate == 0.0:
            return cost - self.value_rate * availability
        own = 0.0
        for node in plan.costs:
            key = (
                node,
                plan._preventive.get(node),
                plan._inspection.get(node),
            )
            if key not in self._own:
                self._own[key] = _discounted_long_run.node_eac(
                    plan, node, self.rate
                )
            own += self._own[key]
        return own + _discounted_long_run.system_terms(
            plan, availability, self.value_rate
        )

    def less_npv(self, plan) -> float:
        """Less ``plan``'s expected net present value over the horizon."""
        return -plan.expected_npv(
            self.horizon,
            discount_rate=self.rate,
            value_rate=self.value_rate,
        ).npv

    def achieved(self, score: float, salaries: float = 0.0) -> float:
        """The objective's value at a ``score``: the equivalent annual
        cost, or the net present value; with the repair crews'
        ``salaries`` per unit time, left out of the score, paid."""
        if self.objective == "npv":
            span = (
                -math.expm1(-self.rate * self.horizon) / self.rate
                if self.rate
                else self.horizon
            )
            return -score - salaries * span
        return score + salaries

    def basis(self, rbd) -> str:
        """What the value achieved is made of, and what is approximate
        in it: said on the plan."""
        if self.objective == "npv":
            return (
                "The expected net present value over the horizon, from "
                "new: expected_npv."
            )
        return _discounted_long_run.basis(rbd, self.rate, self.value_rate)


def _goal(rbd, objective, discount_rate, value_rate, horizon):
    """The checked goal of an interval choice (see ``_Goal``); None for
    the long-run cost rate, ``"cost"``."""
    checks.one_of("objective", objective, OBJECTIVES)
    rate = _discount_rate(discount_rate)
    worth = checks.number_or_nan(value_rate)
    if not (math.isfinite(worth) and worth >= 0.0):
        raise ValueError(
            "value_rate must be a finite number, at least 0 (the value "
            f"earned per unit time while the system works); got "
            f"{value_rate!r}."
        )
    if objective == "cost":
        given = [
            name
            for name, value in (
                ("discount_rate", rate),
                ("value_rate", worth),
                ("horizon", horizon),
            )
            if value
        ]
        if given:
            raise ValueError(
                f"{' and '.join(given)} need{'s' if len(given) == 1 else ''}"
                ' an objective that takes them: objective="eac" (the '
                'equivalent annual cost in the long run) or objective="npv"'
                " (the expected net present value over a horizon)."
            )
        return None
    if objective == "npv":
        length = checks.number_or_nan(horizon) if horizon is not None else 0.0
        if not (math.isfinite(length) and length > 0.0):
            raise ValueError(
                'objective="npv" is over a horizon: give horizon, a '
                f"finite time more than 0; got {horizon!r}."
            )
        return _Goal(objective, rate, worth, float(length))
    if horizon is not None:
        raise ValueError(
            'objective="eac" is the long run, with no horizon: leave '
            'horizon out, or give objective="npv" for the net present '
            "value over it."
        )
    if rate:
        _discounted_long_run.require_discounted(rbd)
    return _Goal(objective, rate, worth, None)


def _long_run_goal(rbd, goal: _Goal) -> Optional[_Goal]:
    """The long-run goal nearest to a net present value's: the
    equivalent annual cost at its rates where the diagram has one worked
    out, else the cost rate (None)."""
    try:
        return _goal(rbd, "eac", goal.rate, goal.value_rate, None)
    except NotImplementedError:
        return None


def _scorer(goal: Optional[_Goal], evaluate, planned, over_time=None):
    """What an interval choice minimises for ``goal``, as a function of
    the intervals (None for the cost rate): ``planned(intervals)`` gives
    the diagram with them for the long run, ``over_time(intervals)`` for
    its curves from new (the same by default)."""
    if goal is None:
        return None
    if goal.objective == "npv":
        build = planned if over_time is None else over_time
        return lambda intervals: goal.less_npv(build(intervals))
    return lambda intervals: goal.eac(planned(intervals), *evaluate(intervals))


def _meets(cost, availability, min_availability, max_cost_rate) -> bool:
    """Whether long-run values meet an interval choice's target."""
    if min_availability is not None and availability < min_availability:
        return False
    if max_cost_rate is not None and cost > max_cost_rate:
        return False
    return True


def _out_of_reach(
    cost, availability, min_availability, max_cost_rate, which: str
) -> ValueError:
    """The error for a target that ``which`` intervals (``"any"``, ``"the
    allowed"``) do not meet, with the best they do."""
    if min_availability is not None:
        return ValueError(
            f"min_availability {min_availability} cannot be met: the "
            f"most {which} intervals give is {availability:.6g}."
        )
    return ValueError(
        f"max_cost_rate {max_cost_rate} cannot be met: the least {which} "
        f"intervals cost is {cost:.6g} per unit time."
    )


def _choose_intervals(
    nodes: list,
    evaluate,
    starts: list,
    bounds: Tuple[np.ndarray, np.ndarray],
    min_availability: Optional[float],
    max_cost_rate: Optional[float],
    score=None,
) -> dict:
    """The intervals (by node) that minimise the cost rate, or, with a cost
    cap, the unavailability, subject to the target: SLSQP over the
    logarithms of the intervals from each of ``starts``, keeping the best
    that meets the target. ``evaluate(intervals)`` gives their exact
    ``(cost rate, availability)``. With ``score`` (see ``_scorer``), they
    minimise ``score(intervals)`` instead, subject to the same target.
    Where none found meets the target, the nearest to it."""
    low, high = bounds
    box = list(zip(low, high))
    options = {"ftol": 1e-12, "maxiter": 200, "eps": 1e-6}
    cache: dict = {}
    scores: dict = {}

    def point(x) -> tuple:
        """``x`` rounded: the intervals evaluated, and returned."""
        return tuple(np.round(np.asarray(x, dtype=float), 12))

    def values(x) -> Tuple[float, float]:
        key = point(x)
        if key not in cache:
            cache[key] = evaluate(
                {node: math.exp(xi) for node, xi in zip(nodes, key)}
            )
        return cache[key]

    # The objective and the constraint, scaled to be about 1.
    cost0, availability0 = values(high)
    down0 = max(1.0 - availability0, 1e-300)
    rate0 = max(abs(cost0), 1e-300)

    def unavailable(x):
        return (1.0 - values(x)[1]) / down0

    def cost(x):
        return values(x)[0] / rate0

    def scored(x) -> float:
        """What is minimised at ``x``, unscaled."""
        if score is None:
            return _objective(*values(x), max_cost_rate)
        key = point(x)
        if key not in scores:
            scores[key] = score(
                {node: math.exp(xi) for node, xi in zip(nodes, key)}
            )
        return scores[key]

    score0 = max(abs(scored(high)), 1e-300) if score is not None else 1.0

    def given(x):
        return scored(x) / score0

    if max_cost_rate is not None:
        objective = unavailable

        def slack(x):
            return (max_cost_rate - values(x)[0]) / (max_cost_rate)

    else:
        objective = cost

        def slack(x):
            assert min_availability is not None
            return (values(x)[1] - min_availability) / (1.0 - min_availability)

    if score is not None:
        objective = given
    constrained = min_availability is not None or max_cost_rate is not None
    if constrained and not any(
        _meets(*values(start), min_availability, max_cost_rate)
        for start in starts
    ):
        # Can the target be met at all? The most available intervals, or
        # the cheapest, from the starts nearest to it first.
        extreme = unavailable if min_availability is not None else cost
        found = []
        for start in sorted(starts, key=extreme):
            reach = minimize(
                extreme, start, method="SLSQP", bounds=box, options=options
            ).x
            found.append(reach)
            if _meets(*values(reach), min_availability, max_cost_rate):
                break
        else:
            nearest = point(min(found + list(starts), key=extreme))
            return {node: math.exp(xi) for node, xi in zip(nodes, nearest)}
        starts = [reach] + list(starts)

    def meets(x) -> bool:
        return _meets(*values(x), min_availability, max_cost_rate)

    if constrained:
        anchor = np.asarray(next(s for s in starts if meets(s)), float)
    best, best_value = None, math.inf
    limits = [{"type": "ineq", "fun": slack}] if constrained else []
    for start in starts:
        found = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=box,
            constraints=limits,
            options=options,
        )
        x, start = np.asarray(found.x, float), np.asarray(start, float)
        if constrained and not meets(x):
            # The optimiser meets the target to its own tolerance: the
            # last point within it on the way from a start that meets it
            # (its own, where it does).
            base = start if meets(start) else anchor
            t = last_within(lambda t: meets(base + t * (x - base)), 0, 1)
            x = base + t * (x - base)
        for candidate in (x, start):
            if not meets(candidate):
                continue
            value = scored(candidate)
            if value < best_value:
                best, best_value = candidate, value
    assert best is not None  # the start that meets the target is kept
    return {node: math.exp(xi) for node, xi in zip(nodes, point(best))}


#: Allowed intervals are chosen by trying every combination, up to this many;
#: by a local search beyond.
_MAX_COMBINATIONS = 2000


#: Plans whose costs are within this share of each other, or whose
#: availabilities are within this of each other, are as good: which is
#: chosen does not hang on the last bits of their arithmetic (#229), as it
#: did for identical members' intervals in turn, and of plans that cost the
#: same the most available is chosen however their costs' last bits fall.
_AS_GOOD = 1e-10


def _lower(a: tuple, b: tuple) -> bool:
    """Whether merit ``a`` is lower than merit ``b``: their ``(value,
    size)`` pairs compared in turn, values within ``_AS_GOOD`` of their
    size taken as equal."""
    for (x, size_x), (y, size_y) in zip(a, b):
        if x == y:
            continue
        if abs(x - y) > _AS_GOOD * max(size_x, size_y) or math.isinf(x - y):
            return x < y
    return False


def _judged(
    cost: float,
    availability: float,
    scored: Optional[float],
    min_availability: Optional[float],
    max_cost_rate: Optional[float],
) -> tuple:
    """What an interval choice judges a plan by, from its long-run values
    and its score (None for the cost rate): (how far from the target, the
    objective, the other one), each with the size its differences are
    measured against. Lower is better (see ``_lower``)."""
    priced = abs(cost)
    if min_availability is not None:
        short = (max(0.0, min_availability - availability), 1.0)
    elif max_cost_rate is not None:
        short = (max(0.0, cost - max_cost_rate), priced)
    else:
        short = (0.0, 1.0)
    down = (1.0 - availability, 1.0)
    if scored is not None:
        return short, (scored, abs(scored)), (cost, priced), down
    if max_cost_rate is None:
        return short, (cost, priced), down
    return short, down, (cost, priced)


def _merit(
    evaluate,
    min_availability: Optional[float],
    max_cost_rate: Optional[float],
    score=None,
) -> Callable[[dict], tuple]:
    """What a plan is judged by (see ``_judged``), as a function of its
    intervals."""

    def merit(intervals: dict) -> tuple:
        cost, availability = evaluate(intervals)
        scored = None if score is None else score(intervals)
        return _judged(
            cost, availability, scored, min_availability, max_cost_rate
        )

    return merit


def _divides(interval: float, full: float) -> bool:
    """Whether ``interval`` divides ``full`` a whole number of times."""
    count = full / interval
    return round(count) >= 1 and abs(count - round(count)) <= 1e-9 * count


def _require_chosen(per_node, chosen: list, name: str) -> None:
    """Raise if a dict of per-node options names a node not chosen
    (#222): a typo would otherwise be dropped."""
    if isinstance(per_node, dict):
        others = [node for node in per_node if node not in chosen]
        if others:
            raise ValueError(
                f"{name} names {others}, which are not among the components "
                f"whose intervals are chosen: {chosen}."
            )


def _choose_from(
    nodes: list,
    options: dict,
    evaluate,
    min_availability: Optional[float],
    max_cost_rate: Optional[float],
    score=None,
) -> dict:
    """The intervals, each from its node's ``options``, that minimise the
    cost rate, or with a cost cap the unavailability, subject to the target:
    every combination when there are at most 2000, a local search (one
    interval changed at a time, from several starts) otherwise. Of plans
    that cost the same, the most available is chosen (and of those as
    available, the cheapest): tests' offsets change no cost. Of plans as
    good (``_AS_GOOD``), the first tried is kept. With ``score`` (see
    ``_scorer``), the lowest ``score(intervals)`` is chosen first, of the
    plans that meet the target. A ValueError if none meets the target,
    giving the best any does."""
    merit = _merit(evaluate, min_availability, max_cost_rate, score)
    count = math.prod(len(options[node]) for node in nodes)
    best: Optional[dict] = None
    best_value: tuple = ()
    if count <= _MAX_COMBINATIONS:
        for combination in itertools.product(
            *(options[node] for node in nodes)
        ):
            candidate = dict(zip(nodes, combination))
            candidate_value = merit(candidate)
            if best is None or _lower(candidate_value, best_value):
                best, best_value = candidate, candidate_value
    else:
        starts = [
            {node: options[node][0] for node in nodes},
            {node: options[node][-1] for node in nodes},
            {node: options[node][len(options[node]) // 2] for node in nodes},
        ]
        for current in starts:
            value = merit(current)
            improved = True
            while improved:
                improved = False
                for node in nodes:
                    for option in options[node]:
                        candidate = {**current, node: option}
                        candidate_value = merit(candidate)
                        if _lower(candidate_value, value):
                            current, value = candidate, candidate_value
                            improved = True
            if best is None or _lower(value, best_value):
                best, best_value = current, value
    assert best is not None
    cost, availability = evaluate(best)
    if not _meets(cost, availability, min_availability, max_cost_rate):
        raise _out_of_reach(
            cost, availability, min_availability, max_cost_rate, "the allowed"
        )
    return best


def _per_given(rbd, node) -> float:
    """How much of the unit a component's task is counted in passes in
    a unit of the diagram's clock: its duty for a task counted in
    operating time, else 1. The interval choices take and give its
    intervals in that unit, as given, and work on the calendar inside."""
    return getattr(rbd, "_operating_tasks", {}).get(node, 1.0)


def _with_intervals(
    rbd, preventive=None, inspection=None, offsets=None
) -> "RepairableRBD":
    """This RBD with the intervals of some of its preventive or
    inspection schedules changed, for the exact long-run values: a
    shallow copy, sharing everything else, including the renewal cycles
    already worked out (kept by interval). ``offsets`` gives some
    inspected components' first tests as shares of their intervals."""
    # The renewal cycles, kept by interval, are shared with the plan;
    # what its own schedules decide is worked out again.
    for name in ("age_cycles", "block_cycles", "tested_units"):
        rbd._cache.kept(name)
    plan = rbd._shallow_copy("ccf_tables")
    if preventive:
        plan._preventive = dict(rbd._preventive)
        for node, interval in preventive.items():
            plan._preventive[node] = rbd._preventive[node]._replace(
                interval=float(interval) / _per_given(rbd, node)
            )
    if inspection:
        plan._inspection = dict(rbd._inspection)
        for node, interval in inspection.items():
            schedule = rbd._inspection[node]
            # An offset keeps its share of the interval (a pair tested
            # half an interval apart stays so).
            share = schedule.offset / schedule.interval
            interval = float(interval) / _per_given(rbd, node)
            plan._inspection[node] = schedule._replace(
                interval=interval,
                offset=share * interval if math.isfinite(interval) else 0.0,
            )
    if offsets:
        plan._inspection = dict(plan._inspection)
        for node, share in offsets.items():
            schedule = plan._inspection[node]
            plan._inspection[node] = schedule._replace(
                offset=float(share) * schedule.interval
            )
    return plan


def _interval_targets(rbd, min_availability, max_cost_rate):
    """The checked targets of an interval choice."""
    if min_availability is not None and max_cost_rate is not None:
        raise ValueError(
            "Give at most one of min_availability and max_cost_rate."
        )
    if not rbd.has_costs:
        raise Refused(
            "Nothing is priced, so no interval costs more than another: "
            "give the components costs (or a downtime_cost_rate)."
        )
    if min_availability is not None:
        if not 0.0 < float(min_availability) < 1.0:
            raise ValueError(
                "min_availability must be a number in (0, 1), got "
                f"{min_availability!r}."
            )
        return float(min_availability), None
    if max_cost_rate is not None:
        if not 0.0 < float(max_cost_rate) < math.inf:
            raise ValueError(
                "max_cost_rate must be a positive number, got "
                f"{max_cost_rate!r}."
            )
        return None, float(max_cost_rate)
    return None, None


def optimal_replacement_intervals(
    rbd,
    nodes: Optional[Collection[Hashable]],
    *,
    allowed,
    min_availability: Optional[float],
    max_cost_rate: Optional[float],
    assume_unlimited_crews: bool,
    objective: str,
    discount_rate: float,
    value_rate: float,
    horizon,
    robust=False,
    uncertainty=None,
    n_draws: int = 200,
    seed=None,
) -> MaintenancePlan:
    """See ``RepairableRBD.optimal_replacement_intervals``."""
    robust = _robust_method(robust)
    chosen = _maintained(rbd, nodes)
    if rbd._upgrades:
        # No long run across an upgrade (as its routes say).
        _requirements._require_no_plans(rbd)
    min_availability, max_cost_rate = _interval_targets(
        rbd, min_availability, max_cost_rate
    )
    if rbd._crews_couple():
        if not assume_unlimited_crews:
            _require_interval_crews(rbd)
        salaries = _crew_salaries(rbd)
        plan = _crews._unlimited(rbd).optimal_replacement_intervals(
            chosen,
            allowed=allowed,
            min_availability=min_availability,
            max_cost_rate=_less_salaries(max_cost_rate, salaries),
            objective=objective,
            discount_rate=discount_rate,
            value_rate=value_rate,
            horizon=horizon,
            robust=robust,
            uncertainty=uncertainty,
            n_draws=n_draws,
            seed=seed,
        )
        return _with_salaries(plan, salaries)
    goal = _goal(rbd, objective, discount_rate, value_rate, horizon)
    _, evaluate, score = _replacement_scoring(rbd, goal)
    if allowed is not None:
        best = _choose_from(
            chosen,
            _allowed_intervals(allowed, chosen, never=True),
            evaluate,
            min_availability,
            max_cost_rate,
            score,
        )
    else:
        best = _searched_replacements(
            rbd, chosen, goal, (min_availability, max_cost_rate)
        )
    cost, availability = evaluate(best)
    plan = _planned(
        rbd,
        {node: float(best[node]) for node in chosen},
        cost,
        availability,
        goal,
        score,
        best,
    )
    if not robust:
        return plan
    options = (
        None
        if allowed is None
        else _allowed_intervals(allowed, chosen, never=True)
    )

    def again(diagram) -> dict:
        """The draw's own best intervals."""
        return dict(
            optimal_replacement_intervals(
                diagram,
                chosen,
                allowed=allowed,
                min_availability=min_availability,
                max_cost_rate=max_cost_rate,
                assume_unlimited_crews=assume_unlimited_crews,
                objective=objective,
                discount_rate=discount_rate,
                value_rate=value_rate,
                horizon=horizon,
            ).intervals
        )

    return dataclasses.replace(
        plan,
        robustness=_robustness(
            rbd,
            {node: float(best[node]) for node in chosen},
            options,
            (objective, discount_rate, value_rate, horizon),
            (min_availability, max_cost_rate),
            robust,
            again,
            uncertainty,
            n_draws,
            seed,
        ),
    )


def _replacement_scoring(rbd, goal):
    """For a choice of age-replacement intervals on ``rbd``: the plan
    with given intervals (for the long run), its long-run cost rate and
    availability, and the score of ``goal`` (None for the cost rate)."""

    def planned(intervals: dict) -> "RepairableRBD":
        return _with_intervals(rbd, preventive=intervals)

    def over_time(intervals: dict) -> "RepairableRBD":
        """The plan for its curves from new: a component never replaced
        has no schedule there."""
        never = [node for node in intervals if math.isinf(intervals[node])]
        if not never:
            return planned(intervals)
        return _with_intervals(
            with_intervals(rbd, dict.fromkeys(never, math.inf), None),
            preventive={
                node: interval
                for node, interval in intervals.items()
                if node not in never
            },
        )

    def evaluate(intervals: dict) -> Tuple[float, float]:
        plan = planned(intervals)
        return plan.expected_cost_rate(), plan.mean_availability()

    return planned, evaluate, _scorer(goal, evaluate, planned, over_time)


#: How robust a choice is, by ``robust``'s values (see ``_robustness``).
ROBUST = {
    True: "neighbours",
    "neighbours": "neighbours",
    "reoptimise": "reoptimise",
}

#: How far a neighbour of a continuously searched interval is: this many
#: times longer, or shorter.
NEIGHBOUR_STEP = 1.25


def _robust_method(robust):
    """``robust`` checked: False, or the method's name."""
    if robust is False or robust is None:
        return False
    if isinstance(robust, (bool, str)) and robust in ROBUST:
        return ROBUST[robust]
    raise ValueError(
        "robust must be False, True (the choice against its neighbours "
        'under each draw) or "reoptimise" (against each draw\'s own best '
        f"intervals, slower); got {robust!r}."
    )


def _neighbours(best: dict, options: Optional[dict]) -> list:
    """The choice and its neighbours: each interval one step either way,
    the next of its ``options``, or ``NEIGHBOUR_STEP`` times longer or
    shorter (an interval of never has none)."""
    out = [dict(best)]
    for node, interval in best.items():
        if options is not None:
            values = options[node]
            k = values.index(interval)
            moved = [values[j] for j in (k - 1, k + 1) if 0 <= j < len(values)]
        elif math.isfinite(interval):
            moved = [interval / NEIGHBOUR_STEP, interval * NEIGHBOUR_STEP]
        else:
            moved = []
        out.extend({**best, node: value} for value in moved)
    return out


def _robustness(
    rbd,
    best: dict,
    options: Optional[dict],
    objective: tuple,
    targets: tuple,
    method: str,
    again,
    uncertainty,
    n_draws: int,
    seed,
) -> PlanRobustness:
    """How the choice ``best`` fares under draws of the uncertain models
    (see ``PlanRobustness``): every candidate scored under each draw's
    diagram by the choice's own objective and targets, with the same
    draws for every candidate; or, with ``"reoptimise"``, against each
    draw's own best intervals (``again(diagram)``)."""
    from repyability.rbd import _repairable_uncertainty as drawn

    min_availability, max_cost_rate = targets
    inputs, groups = drawn.sources(rbd, uncertainty)
    models, group_models = drawn.draws(rbd, inputs, groups, n_draws, seed)
    candidates = (
        [best] if method == "reoptimise" else _neighbours(best, options)
    )
    choices: Optional[list] = [] if method == "reoptimise" else None
    scores = np.empty((n_draws, len(candidates)))
    meets = np.empty((n_draws, len(candidates)), dtype=bool)
    regret = np.empty(n_draws)
    for i in range(n_draws):
        diagram = drawn.build(rbd, inputs, models, group_models, i)
        _, evaluate, score = _replacement_scoring(
            diagram, _goal(diagram, *objective)
        )

        def scored(intervals: dict) -> Tuple[float, bool]:
            cost, availability = evaluate(intervals)
            ok = _meets(cost, availability, min_availability, max_cost_rate)
            if score is not None:
                return score(intervals), ok
            return _objective(cost, availability, max_cost_rate), ok

        for k, candidate in enumerate(candidates):
            scores[i, k], meets[i, k] = scored(candidate)
        if choices is not None:
            try:
                own = again(diagram)
            except ValueError:
                # No intervals meet the target under this draw.
                own = None
            choices.append(own)
            regret[i] = (
                np.nan if own is None else scores[i, 0] - scored(own)[0]
            )
        else:
            feasible = np.where(meets[i], scores[i], np.inf)
            low = float(feasible.min())
            regret[i] = scores[i, 0] - low if math.isfinite(low) else np.nan
    if choices is not None:
        share_best = (
            None
            if options is None
            else float(np.mean([own == best for own in choices]))
        )
        by_candidate: list = []
    else:
        feasible = np.where(meets, scores, np.inf)
        winner = np.argmin(feasible, axis=1)
        has = np.isfinite(feasible.min(axis=1))
        by_candidate = [
            float(np.mean(has & (winner == k))) for k in range(len(candidates))
        ]
        # The choice is best where nothing that meets the target scores
        # lower: ties count for it.
        share_best = float(
            np.mean(meets[:, 0] & (scores[:, 0] <= feasible.min(axis=1)))
        )
    known = regret[np.isfinite(regret)]
    return PlanRobustness(
        method=method,
        candidates=candidates,
        scores=scores,
        meets_target=meets,
        regret=regret,
        share_best=share_best,
        share_best_by_candidate=by_candidate,
        share_meets_target=float(np.mean(meets[:, 0])),
        expected_regret=float(known.mean()) if known.size else float("nan"),
        draw_choices=choices,
        n_draws=n_draws,
        band=drawn.band_of(rbd, inputs, groups),
        held_fixed=drawn.held_fixed(rbd, inputs, groups),
    )


def _planned(
    rbd, intervals, cost, availability, goal, score, best, offsets=None
) -> MaintenancePlan:
    """The plan of an interval choice, with what its ``goal`` (if any)
    comes to at the choice ``best``."""
    if goal is None:
        return MaintenancePlan(intervals, cost, availability, offsets=offsets)
    return MaintenancePlan(
        intervals,
        cost,
        availability,
        offsets=offsets,
        objective=goal.objective,
        discount_rate=goal.rate,
        value_rate=goal.value_rate,
        horizon=goal.horizon,
        objective_value=goal.achieved(score(best)),
        basis=goal.basis(rbd),
    )


#: The intervals looked at along a component's whole range, a decade.
_DENSITY = 10

#: The intervals looked at for each whole number of tests that a time holds
#: (see ``_Search.dip_by_dip``).
_A_TURN = 8

#: What a search compares: a plan's merit (see ``_merit``), and the plan.
_Looked = Tuple[tuple, dict]


def _whole_range(rbd, node) -> np.ndarray:
    """The intervals a search looks at along a component's whole range,
    longest first: the ages its life is spread over (as the single part's
    search has them), in the unit its interval is given in. A component
    that failures do not renew (minimally repaired) can be best replaced
    long after its first would have failed: up to a thousand of its
    lives. One that is tested is so at least ``DECADES`` decades less
    often than by the end of its life, and no more often than its tests
    can be over in between."""
    from repyability.maintenance import _options

    part = rbd.components[node]
    if node in rbd._imperfect:
        oldest = 1e3 * _options._scale(part)
    else:
        oldest = _options.last_failure(part, _options.FAILED_BY)
    ages = _options.spread_ages(part, oldest, _DENSITY)
    if node in rbd._inspection:
        test, shortest = rbd._inspection[node].duration, 0.0
        if test is not None:
            longest = _Duration(test, "test", node).tail()
            shortest = np.nextafter(longest, math.inf)
        shortest = max(shortest, oldest * 10.0**-_options.DECADES)
        ages = np.union1d(ages[ages > shortest], [shortest])
    return ages[::-1] * _per_given(rbd, node)


class _Search:
    """A choice of intervals from the whole of each component's range:
    those that minimise the cost rate, or what ``goal`` or a target makes
    of it (see ``_merit``).

    ``scoring`` is ``_replacement_scoring`` or ``_inspection_scoring``;
    ``ranges``, each component's intervals to look at, longest first;
    ``never``, those that may be left alone (an interval of ``inf``);
    ``acts(node)``, how often a plan acts on a component at least: the
    kind of its action, the action's mean time, and a function of an
    interval giving, for any interval up to it, the longest time between
    two actions, the least number of them a unit of time, and the least
    number of failures a unit of time not spent on them (None if they are
    not known). A net present value takes each plan's curves over the
    horizon, so the long run is searched for its nearest goal first."""

    def __init__(
        self,
        rbd,
        goal: Optional[_Goal],
        scoring,
        ranges: dict,
        never: Collection[Hashable],
        acts,
        targets: Tuple[Optional[float], Optional[float]],
        turns: Optional[dict] = None,
    ):
        self.rbd, self.targets = rbd, targets
        self.turns = turns or {}
        self.ranges, self.never, self.acts = ranges, never, acts
        #: Whether the shortest interval looked at is as good as the best,
        #: by component; and why no shorter one was, where one that might
        #: be the best has values that cannot be worked out.
        self.open: dict = {}
        self.refused: dict = {}
        self.goal = goal
        if goal is not None and goal.objective == "npv":
            self.goal = _long_run_goal(rbd, goal)
        self.planned, self.evaluate, self.score = scoring(rbd, self.goal)
        self.merit = _merit(self.evaluate, *targets, self.score)
        #: The merit by ``goal`` itself, a net present value's too.
        self.by_value = self.merit
        if self.goal is not goal:
            self.by_value = _merit(
                self.evaluate, *targets, scoring(rbd, goal)[2]
            )

    # The long run -------------------------------------------------------

    def best(self, plan: dict) -> dict:
        """The best intervals in the long run, from those of ``plan``: each
        component's along its whole range with the others as given (so that
        like components are given like intervals), then all of them downhill
        together, until another look along each range finds none better."""
        nodes = list(self.ranges)
        plan = {n: self.along(n, plan)[1][n] for n in nodes}
        if len(nodes) == 1:
            return self.within(plan)
        while True:
            used = [node for node in nodes if math.isfinite(plan[node])]
            if used:
                plan = self.downhill(used, [plan])
            before = found = self.merit(plan), plan
            for node in nodes:
                found = _lowest([found, self.along(node, found[1])])
            plan = found[1]
            if found is before:
                return self.within(plan)

    def along(self, node, plan: dict) -> _Looked:
        """``plan`` with ``node``'s interval the best of its whole range,
        the others held. The cost can dip more than once along an interval
        (a life of two modes, or one that ends mostly early), so the range
        is looked at first, and the search goes downhill from every dip in
        it."""
        longest, shortest = self.ranges[node][0], self.ranges[node][-1]
        given = [plan[node]] if shortest < plan[node] < longest else []
        intervals = np.union1d(self.ranges[node], given)[::-1]
        looked = self.look(node, plan, intervals)
        merits = [merit for merit, _ in looked]
        dips = [
            each
            for (merit, each), before, after in zip(
                looked, [None, *merits], [*merits[1:], None]
            )
            if (before is None or _lower(merit, before))
            and (after is None or not _lower(after, merit))
        ]
        # (One shorter than those looked at is not the best, and may be too
        # short for its values to be worked out.)
        least = looked[-1][1][node]
        choices = [self.downhill([node], dips, least)]
        if node in self.turns:
            choices.append(self.dip_by_dip(node, choices[0], least))
        if node in self.never:
            choices.insert(0, {**plan, node: math.inf})
        best = _lowest([(self.merit(each), each) for each in choices])
        self.open[node] = not _lower(best[0], looked[-1][0])
        return best

    def dip_by_dip(self, node, plan: dict, least: float) -> dict:
        """The best plan about ``plan``, by ``node``'s interval (``least`` or
        more), where the cost may dip many times within a range the first
        look steps over.

        A new unit that is sure to work for a time ``turn``, or fails at
        about that age, fails just before one of its tests or just after it,
        by how many whole intervals fill the ``turn``: the cost dips once
        for each number of them, and each dip's bottom is a little higher
        or lower than the next one's. ``turns`` has each ``turn``, and how
        long a test takes. The intervals looked at put a whole number of
        ``_A_TURN``-ths of an interval in it, from a whole interval more
        than the best's to one fewer, until that finds none better."""
        best = self.merit(plan), plan
        longest = self.ranges[node][0]
        for turn, test in self.turns[node]:
            looked: set = set()
            before = None
            while best is not before and best[1][node] > test:
                before = best
                middle = round(_A_TURN * turn / (best[1][node] - test))
                for k in range(middle - _A_TURN, middle + _A_TURN + 1):
                    if k < 1 or k in looked:
                        continue
                    looked.add(k)
                    interval = test + turn * _A_TURN / k
                    if least <= interval <= longest:
                        each = {**plan, node: interval}
                        best = _lowest([best, (self.merit(each), each)])
        if best[1] is plan:
            return plan
        return self.downhill([node], [best[1]], least)

    def look(self, node, plan: dict, intervals) -> List[_Looked]:
        """``plan`` with each of ``node``'s ``intervals``, longest first,
        as far as a shorter one could still be the best (and its values
        can be worked out)."""
        limit = self.limit(node, plan)
        looked: List[_Looked] = []
        best = None
        for interval in intervals:
            each = {**plan, node: float(interval)}
            try:
                looked.append((self.merit(each), each))
            except NotImplementedError as why:
                if not looked:
                    raise
                ages = self.ranges[node]
                self.ranges[node] = ages[ages > interval]
                self.refused[node] = str(why)
                break
            if best is None or _lower(looked[-1][0], best):
                best = looked[-1][0]
            if limit is not None and not _lower(limit(interval), best):
                break
        return looked

    def limit(self, node, plan: dict):
        """What no plan can better with ``node``'s interval at most a given
        one, the others' ``plan``'s, as a function of it: the merit of the
        least cost and score there can be, those of the rest of the
        diagram with the node always up and of what is done to it, and of
        the most availability. None where they are not known."""
        acts = self.acts(node)
        shared = any(node in group.members for group in self.rbd._joint_groups)
        if acts is None or shared:
            return None
        action, lasting, at_least = acts
        diagram, goal = self.planned(plan), self.goal
        held = {"working_nodes": [node]}, {"broken_nodes": [node]}
        up, down = (diagram.expected_cost_rate(**each) for each in held)
        most, least = (diagram.mean_availability(**each) for each in held)
        prices = diagram.costs.get(node, {})
        # (A task that replaces a unit the others restore partly may have a
        # price of its own.)
        priced = {f"{action}_cost"} | ({"replacement_cost"} & prices.keys())
        price = min(_mean_cost(prices.get(key, 0.0)) for key in priced)
        fixing = sum(
            _mean_cost(prices.get(key, 0.0))
            for key in diagram.PER_FAILURE_COST_KEYS
        )
        repair = _mean_time(diagram.components[node].time_to_replace)
        rate = 0.0 if goal is None else goal.rate
        if goal is not None:
            others = diagram._shallow_copy()
            others.costs = {
                n: c for n, c in diagram.costs.items() if n != node
            }
            scored_up = goal.eac(others, up, most)
            scored_down = goal.eac(others, down, least)

        def within(interval: float) -> tuple:
            apart, often, failing = at_least(interval)

            def cost(up: float, down: float, rate: float) -> float:
                """The least there can be, a line in the number of actions
                a unit of time. (Discounted, a failure put off costs less,
                and a node's own downtime is left out.)"""
                if rate:
                    down, failures = up, 0.0
                else:
                    failures = failing * (fixing + (down - up) * repair)
                per_action = price * math.exp(-rate * apart)
                return up + min(
                    n * per_action
                    + (down - up) * n * lasting
                    + (1.0 - n * lasting) * failures
                    for n in ([often, 1.0 / lasting] if lasting else [often])
                )

            off = often * lasting
            off += (1.0 - off) * failing * repair
            return _judged(
                cost(up, down, 0.0),
                most - (most - least) * off,
                None if goal is None else cost(scored_up, scored_down, rate),
                *self.targets,
            )

        return within

    def downhill(self, nodes: list, starts: list, least: float = 0.0) -> dict:
        """From each of ``starts`` (plans that use all of ``nodes``), the
        intervals of ``nodes`` moved downhill together (to ``least`` or
        more), the others held: the best of them (see ``_choose_intervals``).
        """
        held, score = starts[0], self.score
        ranges = [self.ranges[n] for n in nodes]
        ends = [(max(ages[-1], least), ages[0]) for ages in ranges]
        low, high = np.log(np.transpose(ends))
        moved = _choose_intervals(
            nodes,
            lambda some: self.evaluate({**held, **some}),
            [
                np.clip(np.log([plan[n] for n in nodes]), low, high)
                for plan in starts
            ],
            (low, high),
            *self.targets,
            score and (lambda some: score({**held, **some})),
        )
        return {**held, **moved}

    # Over a horizon -----------------------------------------------------

    def over_horizon(self, plan: dict, ends: dict) -> dict:
        """The best intervals for a net present value, from the long run's
        best ``plan``: each component's in turn, the others held, until a
        pass over them gains next to nothing. ``ends``, by component: the
        horizon in the unit of its interval, and the share of an interval
        its first action is done at (0: at the interval)."""
        best = self.by_value(plan), plan
        while True:
            before = best[0][1][0]
            for node, (horizon, share) in ends.items():
                best = self.by_stretches(best, node, horizon, share)
            lowest, size = best[0][1]
            if len(ends) == 1 or before - lowest <= 1e-4 * size:
                return self.within(best[1])

    def by_stretches(
        self, best: _Looked, node, horizon: float, share: float
    ) -> _Looked:
        """``best`` with ``node``'s interval the best over the ``horizon``.
        What falls due at the horizon or later is not done, so along an
        interval the value jumps wherever a whole number of them fills the
        horizon, and is smooth from one such interval to the next. Of the
        stretches about the plan's own interval, the two that start best
        are searched, and never is compared with them."""
        plan = best[1]

        def at(interval: float) -> _Looked:
            each = {**plan, node: interval}
            return self.by_value(each), each

        def start(k: int) -> float:
            """Where stretch ``k`` starts: ``k`` actions, the last on the
            horizon. The stretch before starts where it ends."""
            return horizon / (k + share)

        first = 0 if share else 1
        own = max(first, math.floor(horizon / plan[node] - share))
        shortest = self.ranges[node][-1]
        starts = [
            at(start(k))
            for k in range(max(first, own - 1), own + 3)
            if start(k) >= shortest
        ]
        in_order = sorted(
            [best, *starts], key=lambda each: [value for value, _ in each[0]]
        )
        stretches = dict.fromkeys(
            math.ceil((horizon / each[node] - share) * (1.0 - 1e-12))
            for _, each in in_order
        )
        searched = [
            _closed_in(at, max(start(k), shortest), start(k - 1))
            for k in [k for k in stretches if k > first][:2]
        ]
        never = [at(math.inf)] if node in self.never else []
        return _lowest([best, *starts, *searched, *never])

    # Tests that can miss a failure --------------------------------------

    def dividing(self, node, full: float) -> dict:
        """The interval of a component whose tests can miss a failure
        (#221), from those that divide its full tests' interval ``full``
        (``full / k``, the whole of it full tests alone): from some 50
        spread evenly in their logarithms, then as many between the best's
        neighbours, until those are all there are (or the shortest looked
        at is as good as any). For a net present value, they go down to a
        tenth of the long run's best."""

        def among(last: int, look) -> int:
            first = 1
            while True:
                spread = np.round(np.geomspace(first, last, 50)).astype(int)
                ks = sorted(set(spread.tolist()))
                looked = look([full / k for k in ks])
                best = _lowest(looked)
                i = [each is best for each in looked].index(True)
                self.open[node] = not _lower(best[0], looked[-1][0])
                if self.open[node] or len(ks) == last - first + 1:
                    return ks[i]
                first, last = ks[max(i - 1, 0)], ks[i + 1]

        k = among(
            max(1, math.floor(full / self.ranges[node][-1])),
            lambda intervals: self.look(node, {}, intervals),
        )
        if self.by_value is not self.merit:
            k = among(
                10 * k,
                lambda intervals: [
                    (self.by_value({node: t}), {node: t}) for t in intervals
                ],
            )
        return self.within({node: full / k})

    # What is given ------------------------------------------------------

    def within(self, plan: dict) -> dict:
        """``plan``, the best found; a ValueError if it does not meet the
        target, giving the best it does."""
        cost, availability = self.evaluate(plan)
        if not _meets(cost, availability, *self.targets):
            raise _out_of_reach(cost, availability, *self.targets, "any")
        return plan

    def warned(self, plan: dict) -> dict:
        """``plan``, the best found, with a warning for each interval at
        an end of those looked at, as one past it may be better."""
        for node, interval in plan.items():
            if math.isinf(interval):
                continue
            if self.open[node]:
                end = "shortest looked at, and a shorter one"
                why = self.refused.get(
                    node, "price what is done at each and the downtime"
                )
            elif interval >= 0.99 * self.ranges[node][0]:
                end = "longest looked at, and a longer one, or none,"
                why = (
                    "a unit repaired imperfectly and never replaced has no "
                    "exact long-run value: simulate it, with cost()"
                )
            else:
                continue
            warnings.warn(
                f"The interval found for component {node!r}, "
                f"{interval:.6g}, is the {end} may be as good or better "
                f"({why}). Give the intervals you would accept in allowed "
                "to choose from those.",
                UserWarning,
                stacklevel=outside_level(),
            )
        for node, why in self.refused.items():
            if self.open[node]:
                continue  # (said above)
            shortest = self.ranges[node][-1]
            limit = self.limit(node, {**plan, node: shortest})
            if limit is None or _lower(limit(shortest), self.merit(plan)):
                warnings.warn(
                    f"The plan found for component {node!r} is the best of "
                    f"intervals of {shortest:.6g} or longer. A shorter one "
                    "may be better, and is not compared, as its exact "
                    f"values cannot be worked out. {why}",
                    UserWarning,
                    stacklevel=outside_level(),
                )
        return plan


def _closed_in(at, low: float, high: float) -> _Looked:
    """The best plan of ``at``, a function of an interval, between two
    intervals that a single dip lies between: by golden sections of its
    logarithm, to a five-hundredth of it."""
    low, high = math.log(low), math.log(high)
    golden = 0.5 * (math.sqrt(5.0) - 1.0)
    left, right = high - golden * (high - low), low + golden * (high - low)
    at_left, at_right = at(math.exp(left)), at(math.exp(right))
    while high - low > 2e-3:
        if _lower(at_right[0], at_left[0]):
            low, left, at_left = left, right, at_right
            right = low + golden * (high - low)
            at_right = at(math.exp(right))
        else:
            high, right, at_right = right, left, at_left
            left = high - golden * (high - low)
            at_left = at(math.exp(left))
    return _lowest([at_left, at_right])


def _lowest(looked: List[_Looked]) -> _Looked:
    """The best of plans with their merits, the first of those as good."""
    best = looked[0]
    for each in looked[1:]:
        if _lower(each[0], best[0]):
            best = each
    return best


def _searched_replacements(
    rbd,
    chosen: list,
    goal: Optional[_Goal],
    targets: Tuple[Optional[float], Optional[float]],
) -> dict:
    """The age-replacement intervals of ``chosen`` that
    ``optimal_replacement_intervals`` gives without ``allowed``: the best
    of their whole ranges, or of never replacing them."""

    def acts(node):
        """A cycle ends at a replacement with the chance of reaching its
        age, and lasts no longer than that and the repair or the
        replacement; repaired minimally until then, with every repair there
        may be on the way. Restored only partly at each such age, it goes on
        to another at least after the first."""
        imperfect = rbd._imperfect.get(node)
        if imperfect and _requirements._minimal_cycle_blocker(rbd, node):
            return None
        part, per_given = rbd.components[node], _per_given(rbd, node)
        lasting = _mean_time(rbd._preventive[node].duration)
        off = max(lasting, _mean_time(part.time_to_replace))

        def at_least(interval: float) -> Tuple[float, float, float]:
            age = interval / per_given
            if imperfect and imperfect.q < 1.0:
                times = _virtual_age.failure_times(
                    part.reliability, imperfect.q
                )
                failures, _, reaching = times.cycle(
                    imperfect.replace_after, age
                )[1:]
                repair = _mean_time(part.time_to_replace)
                lasts = age + (failures * repair if repair else 0.0)
            elif imperfect:
                n = imperfect.replace_after or math.inf
                h = float(np.ravel(part.reliability.Hf(np.array([age])))[0])
                reaching = float(gammaincc(n, h)) if n < math.inf else 1.0
                repair = _mean_time(part.time_to_replace)
                lasts = age + (min(h, n) * repair if repair else 0.0)
            else:
                reaching = float(np.ravel(part.reliability_function(age))[0])
                if node in rbd._restoring:
                    reaching /= 1.0 + reaching
                lasts = age
            return lasts + off, reaching / (lasts + off), 0.0

        return "preventive", lasting, at_least

    search = _Search(
        rbd,
        goal,
        _replacement_scoring,
        {node: _whole_range(rbd, node) for node in chosen},
        # (Failures that do not renew a unit only grow: never replacing it
        # has no long run, but for its replacement at a failure.)
        {
            node
            for node in chosen
            if node not in rbd._imperfect
            or rbd._imperfect[node].replace_after is not None
        },
        acts,
        targets,
    )
    best = search.best(
        {n: rbd._preventive[n].interval * _per_given(rbd, n) for n in chosen}
    )
    if goal is not None and goal.objective == "npv":
        best = search.over_horizon(
            best,
            {n: (goal.horizon * _per_given(rbd, n), 0.0) for n in chosen},
        )
    return search.warned(best)


def _turns(part, test, per_given: float) -> list:
    """``(turn, test)`` for ``_Search.dip_by_dip``, in the unit an interval
    is given in: how long after a test's repair begins a new unit's failures
    start, stop or are thickest (where its life may jump or bend, and its
    median), and how long a ``test`` takes."""
    ages = model_breaks(part.reliability)
    try:
        ages = np.append(ages, np.ravel(part.reliability.qf(0.5)))
    except MODEL_ERRORS:
        pass  # a life whose quantiles cannot be taken
    ages = np.unique(ages[(ages > 0.0) & np.isfinite(ages)])
    repair, lasting = _mean_time(part.time_to_replace), _mean_time(test)
    return [((age + repair) * per_given, lasting * per_given) for age in ages]


def _searched_inspection(
    rbd,
    node,
    goal: Optional[_Goal],
    targets: Tuple[Optional[float], Optional[float]],
) -> dict:
    """The test interval of ``node``, the one component with hidden
    failures, that ``optimal_inspection_intervals`` gives without
    ``allowed``: the best of its whole range, or of never testing it."""
    part, schedule = rbd.components[node], rbd._inspection[node]
    per_given = _per_given(rbd, node)

    def acts(_):
        """Each unit works for its life, waits at most until the next test
        (that finds every failure), and is repaired; the tests that would
        fall in the repair, or in the test before it, are not done."""
        life, lasting = map(_mean_time, (part.reliability, schedule.duration))
        repair = _mean_time(part.time_to_replace)
        full = schedule.period if schedule.partial else 0.0

        def at_least(interval: float) -> Tuple[float, float, float]:
            apart = interval / per_given
            often = life / (life + lasting + repair) / apart
            return apart, often, 1.0 / (life + repair + max(apart, full))

        return "inspection", lasting, at_least

    search = _Search(
        rbd,
        goal,
        _inspection_scoring,
        {node: _whole_range(rbd, node)},
        {node},
        acts,
        targets,
        {node: _turns(part, schedule.duration, per_given)},
    )
    if schedule.partial:
        best = search.dividing(node, schedule.period * per_given)
        return search.warned(best)
    best = search.best({node: schedule.interval * per_given})
    if goal is not None and goal.objective == "npv":
        share = schedule.offset / schedule.interval
        ends = {node: (goal.horizon * per_given, share)}
        best = search.over_horizon(best, ends)
    return search.warned(best)


def _inspection_scoring(rbd, goal):
    """``_replacement_scoring``, for a choice of test intervals: a
    component never tested (an interval of ``inf``) is failed in the long
    run, and has no test within the horizon."""

    def never(intervals: dict) -> list:
        return [node for node in intervals if math.isinf(intervals[node])]

    def planned(intervals: dict) -> "RepairableRBD":
        return _with_intervals(rbd, inspection=intervals)

    def over_time(intervals: dict) -> "RepairableRBD":
        """The plan for its curves from new."""
        late = dict.fromkeys(never(intervals), 2.0 * goal.horizon)
        return _with_intervals(
            rbd,
            inspection={**intervals, **late},
            offsets=dict.fromkeys(late, 0.0),
        )

    def evaluate(intervals: dict) -> Tuple[float, float]:
        failed = never(intervals)
        plan = planned({n: t for n, t in intervals.items() if n not in failed})
        return (
            plan.expected_cost_rate(broken_nodes=failed),
            plan.mean_availability(broken_nodes=failed),
        )

    return planned, evaluate, _scorer(goal, evaluate, planned, over_time)


def _mean_time(duration) -> float:
    """A repair's, a replacement's or a test's mean time (None: none)."""
    return 0.0 if duration is None else float(model_mean(duration))


def optimal_inspection_intervals(
    rbd,
    nodes: Optional[Collection[Hashable]],
    *,
    allowed,
    min_availability: Optional[float],
    max_cost_rate: Optional[float],
    assume_unlimited_crews: bool,
    offset_shares,
    objective: str,
    discount_rate: float,
    value_rate: float,
    horizon,
) -> MaintenancePlan:
    """See ``RepairableRBD.optimal_inspection_intervals``."""
    chosen = _inspected(rbd, nodes)
    if rbd._upgrades:
        # No long run across an upgrade (as its routes say).
        _requirements._require_no_plans(rbd)
    min_availability, max_cost_rate = _interval_targets(
        rbd, min_availability, max_cost_rate
    )
    if rbd._crews_couple():
        if not assume_unlimited_crews:
            _require_interval_crews(rbd)
        salaries = _crew_salaries(rbd)
        plan = _crews._unlimited(rbd).optimal_inspection_intervals(
            chosen,
            allowed=allowed,
            min_availability=min_availability,
            max_cost_rate=_less_salaries(max_cost_rate, salaries),
            offset_shares=offset_shares,
            objective=objective,
            discount_rate=discount_rate,
            value_rate=value_rate,
            horizon=horizon,
        )
        return _with_salaries(plan, salaries)
    goal = _goal(rbd, objective, discount_rate, value_rate, horizon)
    for node in chosen:
        _requirements._require_tested_exact(rbd, node)
    _, evaluate, score = _inspection_scoring(rbd, goal)
    if offset_shares is not None:
        if allowed is None:
            raise ValueError(
                "offset_shares are chosen with intervals from allowed: "
                "give allowed (when a lone component is tested changes "
                "nothing in the long run)."
            )
        return _choose_tests(
            rbd,
            chosen,
            _dividing(rbd, _allowed_intervals(allowed, chosen)),
            _allowed_shares(offset_shares, chosen),
            min_availability,
            max_cost_rate,
            goal,
        )
    if allowed is None:
        _requirements._require_one_inspected(rbd)
        best = _searched_inspection(
            rbd, chosen[0], goal, (min_availability, max_cost_rate)
        )
    else:
        best = _choose_from(
            chosen,
            _dividing(rbd, _allowed_intervals(allowed, chosen)),
            evaluate,
            min_availability,
            max_cost_rate,
            score,
        )
    cost, availability = evaluate(best)
    # The offsets the plan's tests keep: each its share of the interval
    # (never tested, it has no first test).
    offsets_kept = {
        node: (
            float(best[node])
            * rbd._inspection[node].offset
            / rbd._inspection[node].interval
            if math.isfinite(best[node])
            else math.inf
        )
        for node in chosen
    }
    return _planned(
        rbd,
        {node: float(best[node]) for node in chosen},
        cost,
        availability,
        goal,
        score,
        best,
        offsets=offsets_kept,
    )


def _dividing(rbd, options: dict) -> dict:
    """``options``, the intervals allowed each chosen component,
    checked to divide its full tests' interval where its tests can
    miss a failure (#221): every full test is a whole number of tests
    on, so an interval that does not divide it cannot be its."""
    for node, intervals in options.items():
        schedule = rbd._inspection[node]
        if not schedule.partial:
            continue
        full = schedule.period * _per_given(rbd, node)
        bad = [i for i in intervals if not _divides(i, full)]
        if bad:
            some = ", ".join(f"{full / k:g}" for k in range(1, 5))
            raise ValueError(
                f"The tests of component {node!r} can miss a failure, so "
                f"its full tests' interval, {full:g}, must be a whole "
                "number of its test intervals: "
                f"{', '.join(map(repr, bad))} "
                f"do{'es' if len(bad) == 1 else ''} not divide it. Allow "
                f"intervals that do ({some}, ...)."
            )
    return options


def _require_interval_crews(rbd) -> None:
    """Raise if a component can wait for a repair crew, for the interval
    choices (see ``_INTERVAL_CREWS``)."""
    _crews._require_unlimited_crews(rbd, *_INTERVAL_CREWS)


def _less_salaries(max_cost_rate, salaries: float):
    """A ``max_cost_rate`` for the plan without the crews' ``salaries``
    (see ``_crews._unlimited``), which every plan pays."""
    if max_cost_rate is None or not salaries:
        return max_cost_rate
    if max_cost_rate <= salaries:
        raise ValueError(
            f"max_cost_rate {max_cost_rate} cannot be met: the repair "
            f"crews' salaries alone cost {salaries:.6g} per unit time."
        )
    return max_cost_rate - salaries


def _with_salaries(plan: MaintenancePlan, salaries: float) -> MaintenancePlan:
    """``plan``, chosen without the crews' ``salaries``, with them."""
    if not salaries:
        return plan
    achieved = plan.objective_value
    if achieved is not None:
        # Its score again, with the salaries paid.
        goal = _Goal(
            plan.objective, plan.discount_rate, plan.value_rate, plan.horizon
        )
        achieved = goal.achieved(
            -achieved if plan.objective == "npv" else achieved, salaries
        )
    return dataclasses.replace(
        plan, cost_rate=plan.cost_rate + salaries, objective_value=achieved
    )


def with_intervals(rbd, intervals, offsets) -> "RepairableRBD":
    """See ``RepairableRBD.with_intervals``."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if isinstance(intervals, MaintenancePlan):
        if offsets is None:
            offsets = intervals.offsets
        intervals = intervals.intervals
    offsets = dict(offsets or {})
    components = dict(rbd._init_args["components"])
    for node in list(dict(intervals)) + list(offsets):
        _requirements._require_component(rbd, node, "with_intervals")
    for node, interval in dict(intervals).items():
        spec = components.get(node)
        # A component has one schedule at most (see the constructor).
        kinds = [
            kind
            for kind in ("preventive", "inspection")
            if isinstance(spec, dict) and spec.get(kind) is not None
        ]
        if not kinds:
            raise ValueError(
                f"Node {node!r} has no maintenance or test schedule to "
                "give an interval."
            )
        (kind,) = kinds
        assert isinstance(spec, dict)
        if node in offsets and kind != "inspection":
            raise ValueError(
                f"Node {node!r} has an offset but no test schedule: an "
                "offset is the time of a component's first test."
            )
        old = dict(spec[kind])
        interval = float(interval)
        new = {**old, "interval": interval}
        if kind == "inspection":
            if node in offsets:
                new["offset"] = float(offsets[node])
            elif old.get("offset"):
                share = float(old["offset"]) / float(old["interval"])
                new["offset"] = share * interval
        spec = {**spec, kind: new}
        if kind == "preventive" and math.isinf(interval):
            if old.get("policy", "age") != "age":
                raise ValueError(
                    f"Node {node!r}: only age replacement can be left to "
                    "failures (an interval of inf)."
                )
            spec = {k: v for k, v in spec.items() if k != "preventive"}
        components[node] = spec
    unknown = set(offsets) - set(dict(intervals))
    for node in unknown:
        spec = components.get(node)
        if not (isinstance(spec, dict) and spec.get("inspection")):
            raise ValueError(
                f"Node {node!r} has an offset but no test schedule."
            )
        components[node] = {
            **spec,
            "inspection": {
                **spec["inspection"],
                "offset": float(offsets[node]),
            },
        }
    return RepairableRBD(**{**rbd._init_args, "components": components})


def _choose_tests(
    rbd,
    chosen: list,
    intervals: dict,
    shares: dict,
    min_availability: Optional[float],
    max_cost_rate: Optional[float],
    goal: Optional[_Goal] = None,
) -> MaintenancePlan:
    """``optimal_inspection_intervals`` with the offsets chosen too: each
    node's interval from ``intervals`` and its first test's share of it
    from ``shares``, searched together as ``_choose_from`` searches
    intervals."""
    if set(chosen) == set(rbd._inspection):
        # Shifting every test by one time changes nothing in the long
        # run: the first node's tests are kept from 0.
        shares = {**shares, chosen[0]: (0.0,)}
    options = {("interval", n): intervals[n] for n in chosen}
    options.update({("offset", n): shares[n] for n in chosen})

    def planned(choice: dict) -> "RepairableRBD":
        return _with_intervals(
            rbd,
            inspection={n: choice[("interval", n)] for n in chosen},
            offsets={n: choice[("offset", n)] for n in chosen},
        )

    def evaluate(choice: dict) -> Tuple[float, float]:
        plan = planned(choice)
        return plan.expected_cost_rate(), plan.mean_availability()

    score = _scorer(goal, evaluate, planned)
    best = _choose_from(
        list(options),
        options,
        evaluate,
        min_availability,
        max_cost_rate,
        score,
    )
    cost, availability = evaluate(best)
    return _planned(
        rbd,
        {n: float(best[("interval", n)]) for n in chosen},
        cost,
        availability,
        goal,
        score,
        best,
        offsets={
            n: float(best[("offset", n)] * best[("interval", n)])
            for n in chosen
        },
    )


def _allowed_shares(offsets, chosen: list) -> dict:
    """``offsets`` (see ``optimal_inspection_intervals``) as a sorted
    tuple of shares of the interval per chosen node."""
    if isinstance(offsets, str):
        if offsets != "stagger":
            raise ValueError(
                "offset_shares must be shares of the interval in [0, "
                "1), a dict of them per node, or 'stagger', got "
                f"{offsets!r}."
            )
        n = len(chosen)
        return {node: tuple(k / n for k in range(n)) for node in chosen}
    per_node = (
        offsets
        if isinstance(offsets, dict)
        else {node: offsets for node in chosen}
    )
    _require_chosen(per_node, chosen, "offset_shares")
    out = {}
    for node in chosen:
        if node not in per_node:
            raise ValueError(
                f"offset_shares gives no share of the interval for node "
                f"{node!r}: give one, in [0, 1), for each of {chosen}."
            )
        given = per_node[node]
        if isinstance(given, (str, bytes)) or not isinstance(
            given, Collection
        ):
            given = [given]
        values = []
        for value in given:
            number = isinstance(
                value, (int, float, np.integer, np.floating)
            ) and not isinstance(value, bool)
            share = float(value) if number else float("nan")
            if not 0.0 <= share < 1.0:
                raise ValueError(
                    "offset_shares are shares of the interval, in [0, "
                    f"1), got {value!r} for node {node!r}."
                )
            values.append(share)
        if not values:
            raise ValueError(
                f"offset_shares gives no share of the interval for node "
                f"{node!r}."
            )
        out[node] = tuple(sorted(set(values)))
    return out


def _inspected(rbd, nodes) -> list:
    """The components with hidden failures named by ``nodes`` (all of
    them by default), checked."""
    if nodes is None:
        if not rbd._inspection:
            raise Refused(
                "No component has hidden failures: give the components "
                "an 'inspection' schedule to have its interval chosen."
            )
        chosen = list(rbd._inspection)
    else:
        chosen = list(nodes)
        if not chosen:
            raise ValueError("nodes is empty.")
        for node in chosen:
            _requirements._require_component(rbd, node, "nodes")
            if node not in rbd._inspection:
                raise ValueError(
                    f"Node {node!r} has no hidden failures: give it an "
                    "'inspection' schedule to have its interval chosen."
                )
    return chosen


def _allowed_intervals(allowed, chosen: list, never: bool = False) -> dict:
    """``allowed`` as a sorted tuple of intervals per chosen node; with
    ``never``, ``inf`` among them (never replacing a component)."""
    per_node = (
        allowed
        if isinstance(allowed, dict)
        else {node: allowed for node in chosen}
    )
    _require_chosen(per_node, chosen, "allowed")
    options = {}
    for node in chosen:
        if node not in per_node:
            raise ValueError(f"allowed gives no intervals for node {node!r}.")
        values = []
        for value in per_node[node]:
            try:
                interval = float(value)
            except (TypeError, ValueError):
                interval = float("nan")
            if not (0.0 < interval < math.inf or (never and interval > 0.0)):
                kind = (
                    "positive numbers (inf for never)"
                    if never
                    else "positive, finite numbers"
                )
                raise ValueError(
                    f"allowed intervals must be {kind}, got {value!r} "
                    f"for node {node!r}."
                )
            values.append(interval)
        if not values:
            raise ValueError(f"allowed gives no intervals for node {node!r}.")
        options[node] = tuple(sorted(set(values)))
    return options


def _maintained(rbd, nodes) -> list:
    """The components under age replacement named by ``nodes`` (all of
    them by default), checked."""
    if nodes is None:
        chosen = [
            node
            for node, schedule in rbd._preventive.items()
            if schedule.policy == "age"
        ]
        if not chosen:
            raise Refused(
                "No component is under age replacement: give the "
                "components a 'preventive' schedule to have its "
                "interval chosen."
            )
        return chosen
    chosen = list(nodes)
    if not chosen:
        raise ValueError("nodes is empty.")
    for node in chosen:
        schedule = rbd._preventive.get(node)
        if schedule is None or schedule.policy != "age":
            raise ValueError(
                f"Node {node!r} is not a component under age "
                "replacement: give it a 'preventive' schedule with "
                "'policy': 'age' to have its interval chosen."
            )
    return chosen
