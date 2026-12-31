"""How each analysis of a single part is computed: the work of
``NonRepairable.analysis_routes`` and ``Repairable.analysis_routes``.
Refusals come from the checks the methods run."""

from functools import partial
from typing import TYPE_CHECKING, Dict

from repyability.maintenance._cycles import _require_cif
from repyability.maintenance._life import _span
from repyability.maintenance._opportunities import (
    require_failure_price,
)
from repyability.maintenance._options import _require_closed_form
from repyability.maintenance._window_cost import _check_part
from repyability.rbd import routes as r

if TYPE_CHECKING:
    from repyability.non_repairable import NonRepairable
    from repyability.repairable import Repairable

#: When the counts over a window, exact in the default's sense, refuse.
_MANY = (
    "where a window is likely to hold hundreds of failures: use "
    "method='simulate'."
)
#: When a policy on opportunities refuses.
_LONG_CYCLE = (
    "where the opportunities are too long in repeating, or do not repeat, "
    "for what is asked of them: the message names a horizon= to give, or "
    "another method=. For opportunities on real dates, Opportunities.route "
    "says how the policy will be worked out."
)


def part_routes(part: "NonRepairable") -> r.AnalysisRoutes:
    """See ``NonRepairable.analysis_routes``."""
    out: Dict[str, r.AnalysisRoute] = {"failures": _failures(part)}
    life = r.model_route(part.reliability)
    mean = r.mean_route(part.reliability)

    def give(names, route, reason, *checks, needs=life, **more):
        """The route of the methods ``names``: refused by its ``checks``,
        then for a life that lacks what it ``needs``."""
        found = r.checked(route, reason, *checks, **more)
        if found.route != r.REFUSED and needs[0] == r.REFUSED:
            found = r.refused(needs[1])
        out.update(dict.fromkeys(names, found))

    costs = part._require_costs
    estimate = part.model_parameterization == "non-parametric"
    length = (
        "the survival function, linear between the estimate's times, "
        "integrated exactly"
        if estimate
        else "the survival function integrated by quadrature"
    )
    by_length = r.EXACT if estimate else r.NUMERICAL
    give(["avg_replacement_time"], by_length, f"The mean cycle: {length}.")
    give(
        ["cost_rate"],
        by_length,
        f"A cycle's expected cost over its mean length: {length}.",
        costs,
    )
    give(
        ["age_replacement_value"],
        r.NUMERICAL,
        "One cycle's discounted cost and length, by quadrature.",
        costs,
    )
    replacing = r.mean_route(part.time_to_replace)
    worked_out = (r.EXACT, "")
    if mean[0] != r.REFUSED:
        worked_out = _worst(
            "From the mean life and the mean time to replace", mean, replacing
        )
    for name, what in (
        ("mean_availability", "Mean Availability"),
        ("mean_unavailability", "Mean Availability"),
        ("failure_frequency", "Failure frequency"),
    ):
        give(
            [name],
            *worked_out,
            partial(part._require_parametric, what),
            needs=mean,
        )
    _policies(part, give, life[0] != r.REFUSED)
    for name, reason in (
        (
            "compare_replacement_options",
            "Each option's expected failures to the following planned "
            "replacement, from the renewal equation on a grid.",
        ),
        ("delay_effect", "One cycle's cost at each time, by quadrature."),
        (
            "slack_effect",
            "The cost rate at each age, by quadrature, and averaged over "
            "the slack.",
        ),
        (
            "renewal_forecast",
            "The expected failures and renewals from the renewal equation "
            "on a grid.",
        ),
        (
            "skip_next_replacement",
            "The cost to the following planned replacement with and without "
            "this one, by quadrature and on a grid.",
        ),
        (
            "optimal_next_replacement",
            "The best age to wait to, by a search of the cost of waiting, "
            "by quadrature.",
        ),
    ):
        give(
            [name],
            r.NUMERICAL,
            reason,
            partial(_require_closed_form, part, name),
        )
    out["cost_of_waiting_for_visit"] = out["delay_effect"]
    out["cost_of_missed_visit"] = out["delay_effect"]
    counts = (
        "The chance of each number of failures and planned replacements, by "
        "convolving the life on a grid (method='simulate' draws them)."
    )
    give(
        ["cost_distribution", "cost_by_window"],
        r.NUMERICAL,
        counts,
        partial(_check_part, part),
        may_refuse=_MANY,
    )
    give(
        ["counts_by_window"],
        r.NUMERICAL,
        counts,
        partial(_check_part, part, priced=False),
        may_refuse=_MANY,
    )
    give(
        ["optimal_opportunity_policy", "opportunity_policy_cost"],
        r.NUMERICAL,
        "Dynamic programming over the opportunities' cycle and the part's "
        "age, on a grid.",
        partial(require_failure_price, part),
        partial(_span, part),
        may_refuse=_LONG_CYCLE,
    )
    out["next_event"] = r.AnalysisRoute(
        r.SIMULATED,
        "One draw of the life or of the time to replace, from numpy's "
        "global RNG.",
    )
    return r.AnalysisRoutes(out)


def _policies(part: "NonRepairable", give, has_reliability: bool) -> None:
    """The routes of the best replacement age and its policy, undiscounted.
    With no search to make, no costs are needed for the age."""
    if has_reliability and part._best_run_to_failure():
        known = (
            "Planned replacement never pays for this life, so it is run to "
            "failure, with no search. (With a discount_rate, what that costs "
            "is by quadrature.)"
        )
        give(["find_optimal_replacement"], r.EXACT, known)
        give(
            ["optimal_replacement_policy"],
            r.EXACT,
            known,
            part._require_costs,
        )
        return
    give(
        ["find_optimal_replacement", "optimal_replacement_policy"],
        r.NUMERICAL,
        "The cheapest age, by a search of the cost rate.",
        part._require_costs,
    )


def _failures(part: "NonRepairable") -> r.AnalysisRoute:
    """The route of ``failures``: the chance from the life, and the count
    as its one-node diagram's."""
    route, how = r.model_route(part.reliability)
    if route == r.REFUSED:
        return r.refused(how)
    message = r.refusal(part._diagram)
    if message:
        return r.refused(message)
    count = part._diagram().analysis_routes()["expected_events"]
    if count.route == r.REFUSED:
        return r.refused(count.reason)
    worst, reason = _worst(
        "The chance of a failure from the life",
        (route, how),
        (count.route, "the number of them: " + count.reason.rstrip(".")),
    )
    return r.AnalysisRoute(worst, reason, may_refuse=count.may_refuse)


def _worst(reason: str, *parts) -> tuple:
    """The route of a value made of ``parts``, each a route and a phrase:
    the least exact of theirs, and why."""
    route = max((p[0] for p in parts), key=r._RANK.__getitem__)
    return route, f"{reason} ({'; '.join(p[1] for p in parts)})."


def unit_routes(unit: "Repairable") -> r.AnalysisRoutes:
    """See ``Repairable.analysis_routes``."""
    costs = unit._require_costs
    known = unit._analytic
    far = ""
    if known:
        priced = r.EXACT
        counted = "the process's own expected failures by a time (cif)"
    elif unit.is_simulated:
        priced = r.SIMULATED
        counted = "the failures of simulated histories (the model's mcf)"
    else:
        priced = r.NUMERICAL
        counted = "the failures expected between imperfect repairs (surpyval)"
        far = (
            "where a time is so long, or a lifetime changes so fast, that "
            "the failures by it are not worked out: give mc_samples= to "
            "simulate them."
        )
    cost = r.checked(priced, f"From {counted}.", costs, may_refuse=far)
    overhaul = r.checked(
        r.NUMERICAL if known else priced,
        "The cheapest interval, by a search of the cost rate, from "
        f"{counted}.",
        costs,
        may_refuse=(
            "where the expected number of failures is infinite however short "
            "the time, as where each repair leaves the unit much worse: ask "
            "for optimal_failure_limit_policy."
            if far
            else ""
        ),
    )
    if not known:
        nth, how = r.SIMULATED, "The mean of simulated times to the failure."
    elif unit._power_law() is not None:
        nth, how = r.EXACT, "A closed form for a power-law process."
    else:
        nth, how = r.NUMERICAL, "The chance of fewer failures, by quadrature."
    endless = (
        "where the intensity falls so that the failure may never come: its "
        "expected time is infinite, so ask for an overhaul policy instead."
        if nth != r.EXACT
        else ""
    )
    limit = r.checked(
        nth,
        "The cheapest failure to replace at, of the first max_failures. "
        + how,
        costs,
        may_refuse=endless,
    )
    cycles = partial(_require_cif, unit)
    return r.AnalysisRoutes(
        {
            "cost": cost,
            "cost_rate": cost,
            "find_optimal_overhaul_interval": overhaul,
            "optimal_overhaul_policy": overhaul,
            "expected_time_to_nth_failure": r.AnalysisRoute(
                nth, how, may_refuse=endless
            ),
            "find_optimal_replacement_failure_count": limit,
            "optimal_failure_limit_policy": limit,
            "overhaul_replace_cost_rate": r.checked(
                r.EXACT,
                "The expected failures of each period of the cycle, from "
                f"{counted}.",
                costs,
                cycles,
            ),
            "optimal_overhaul_replace_policy": r.checked(
                r.NUMERICAL,
                "Each plan's cheapest setting, by a search of its cost rate.",
                costs,
                cycles,
            ),
        }
    )
