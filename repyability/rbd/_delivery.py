"""``RepairableRBD.delivery`` (UC-172 and UC-173 of the maintenance
README): what a system delivers against a demand that varies over time.

At every instant a system delivers the lesser of its capacity and the
demand, so all that is needed is the time it spends at each capacity in
each of the demand's steps: over a window from ``mission_capacity`` at the
steps' ends; in the long run from ``capacity_distribution`` and each
demand's share of the time; and where those refuse, from simulated
histories, each state's capacity for as long as it lasts. With a tank
between two stages it matters when, and not only how long: the histories
are followed with the tank's level (``_storage``)."""

import math
from dataclasses import replace
from functools import partial
from typing import Optional, Tuple

import numpy as np

from repyability.rbd import (
    _curves,
    _long_run,
)
from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd import (
    _repair_delay,
    _requirements,
    _storage,
    _streams,
    _tally,
    _timeline_runs,
)
from repyability.rbd.demand import DemandSchedule, demand_of
from repyability.rbd.results import Delivery, _meeting
from repyability.utils import checks

METHODS = (None, "exact", "simulate")

#: How many simulations are followed at once, for the memory they take.
_CHUNK = 500

#: The most steps of a demand that are followed in a window, for the memory
#: they take (more than a century of hours).
_STEPS = 1_000_000

#: The times at which a storage's level is given, evenly over the window.
_TIMES = 101


def delivery(
    rbd,
    demand,
    t,
    *,
    storage,
    state,
    working_nodes,
    broken_nodes,
    method,
    mc_samples,
    seed,
    engine,
) -> Delivery:
    """See ``RepairableRBD.delivery``."""
    checks.one_of("method", method, METHODS)
    checks.seed(seed)
    asked = demand_of(demand)
    rbd._require_capacity()
    tank = None
    if storage is not None:
        if t is None or method == "exact":
            raise NotImplementedError(
                "What is delivered through a storage is simulated, over a "
                "window: give a window t (a long one for the long run), and "
                "leave out method='exact'."
            )
        _require_followed(rbd)
        tank = _storage.tank_of(rbd, storage)
    if t is None:
        if method == "simulate":
            raise ValueError(
                "The long run (t None) is not simulated: give a window t "
                "to simulate it over."
            )
        if state:
            raise ValueError(
                "The long run (t None) does not depend on the components' "
                "states: give a window t to start it from them."
            )
        return _in_the_long_run(rbd, asked, working_nodes, broken_nodes)
    t = checks.positive(t, "t")
    _require_steps(asked, t)
    held = {
        "working_nodes": working_nodes,
        "broken_nodes": broken_nodes,
        "state": state,
    }
    slow = _curves.slow_over_time(
        rbd, {*(working_nodes or ()), *(broken_nodes or ())}
    )
    if tank is None and (method == "exact" or (method is None and not slow)):
        try:
            return _over_a_window(rbd, asked, t, held)
        except NotImplementedError:
            if method == "exact":
                raise
    return _simulated(rbd, asked, t, tank, held, mc_samples, seed, engine)


def _require_steps(asked: DemandSchedule, t: float) -> None:
    """Raise if the demand takes more steps in the window than are
    followed."""
    cycles = 1 if asked.period is None else math.ceil(t / asked.period)
    if cycles * len(asked.times) > _STEPS:
        raise NotImplementedError(
            f"The demand takes {cycles * len(asked.times)} steps in the "
            f"window, more than the {_STEPS} that are followed: give a "
            "shorter window t, or ask for the long run (t None)."
        )


def _measured(levels: np.ndarray, demands: np.ndarray) -> np.ndarray:
    """At each capacity (a row) with each demand (a column) asked for, per
    unit of time: what is delivered and what is not, and whether the demand
    is met and whether it is not."""
    met = _meeting(levels[:, None], demands)
    return np.array(
        [
            np.where(met, demands, levels[:, None]),
            np.where(met, 0.0, demands - levels[:, None]),
            met,
            ~met,
        ]
    )


def _result(totals, demanded: float, window: Optional[float], **more):
    """The ``Delivery`` of ``totals``, what ``_measured`` comes to over the
    window (or over a unit of time in the long run)."""
    delivered, shortfall, met, short = map(float, totals)
    return Delivery(
        window=window,
        demanded=demanded,
        delivered=delivered,
        shortfall=shortfall,
        delivered_fraction=delivered / demanded if demanded else math.nan,
        time_short=short,
        met=met / (window or 1.0),
        **more,
    )


def _over_a_window(rbd, asked: DemandSchedule, t: float, held: dict):
    """``delivery`` over a window: what ``mission_capacity`` gives as the
    time spent at each capacity by each step's end, less that by its
    start."""
    starts, ends, demands = asked.steps(t)
    capacity = rbd.mission_capacity(ends, **held)
    spent = np.diff(capacity.probabilities * ends, axis=1, prepend=0.0)
    return _result(
        np.sum(_measured(capacity.levels, demands) * spent, axis=(1, 2)),
        float(demands @ (ends - starts)),
        t,
        method="exact",
    )


def _in_the_long_run(rbd, asked: DemandSchedule, working, broken):
    """``delivery`` in the long run: ``capacity_distribution`` against each
    demand, for its share of the time."""
    demands, shares = asked._shares()
    if len(demands) > 1:
        _require_out_of_step(rbd)
    capacity = rbd.capacity_distribution(working, broken)
    spent = np.outer(capacity.probabilities, shares)
    return _result(
        np.sum(_measured(capacity.levels, demands) * spent, axis=(1, 2)),
        asked.mean,
        None,
        method="exact",
    )


def _require_out_of_step(rbd) -> None:
    """Raise if the system's outages repeat in the long run, as a demand
    does: what is delivered then depends on how the two fall together."""
    if _repeats(rbd):
        raise NotImplementedError(
            "The demand repeats, and so do the outages of the diagram's "
            "components, which are tested or replaced on a calendar, or "
            "fail and are repaired after fixed times: what is delivered in "
            "the long run depends on how the two fall together, which is "
            "not worked out yet. Give a window t, long beside both."
        )


def _repeats(rbd) -> bool:
    """Whether a component here, or in a nested RBD, is down at times that
    never spread out: it is tested or replaced on a calendar, or its life
    and its repair are both made of fixed times."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return _long_run._has_calendar(rbd) or any(
        (
            _repeats(component)
            if isinstance(component, RepairableRBD)
            else all(
                _repair_delay._lengths(getattr(component, model, None))
                for model in ("reliability", "time_to_replace")
            )
        )
        for component in rbd.components.values()
    )


def _require_followed(rbd) -> None:
    """Raise if simulated histories, which say when each component is up,
    do not say what the system can carry."""
    meshed = rbd._too_meshed()
    if meshed is not None:
        raise NotImplementedError(meshed)
    _requirements._require_capacities_given(rbd)
    own = _requirements._markov_levels(rbd)
    if own:
        raise NotImplementedError(
            f"Node(s) {sorted(own, key=str)} have a capacity in each of "
            "their states, and a simulated history says only whether a node "
            "is up. Give them a capacity in the diagram, or ask for the "
            "values worked out (method='exact')."
        )


def _simulated(
    rbd,
    asked: DemandSchedule,
    t: float,
    tank: Optional[_storage.Tank],
    held: dict,
    mc_samples: Optional[int],
    seed,
    engine: str,
) -> Delivery:
    """``delivery`` over a window from ``simulate_timelines``' histories,
    a chunk of them at a time."""
    _require_followed(rbd)
    n = checks.whole_number(
        10_000 if mc_samples is None else mc_samples, "mc_samples"
    )
    seed = _streams.shared_seed(seed)
    chunks = (
        _timeline_runs.simulate(
            rbd,
            t,
            min(_CHUNK, n - first),
            seed,
            held["working_nodes"],
            held["broken_nodes"],
            False,
            engine,
            None,
            first,
            held["state"],
            run=n,
        )
        for first in range(0, n, _CHUNK)
    )
    times = np.linspace(0.0, t, _TIMES)
    if tank is None:
        # (The states' capacities alone are asked of it, against no demand.)
        recorder = _tally._CapacityRecorder(rbd, 1.0)
        totals = np.concatenate(
            [_run_totals(recorder, asked, runs) for runs in chunks], axis=1
        )
    else:
        followed = [
            _storage.followed(tank, runs, asked, times) for runs in chunks
        ]
        totals, levels = (np.concatenate(c, axis=1) for c in zip(*followed))
    starts, ends, demands = asked.steps(t)
    demanded = float(demands @ (ends - starts))

    def error(values) -> float:
        return montecarlo.standard_error(values, False)

    errors = {
        "delivered": error(totals[0]),
        "shortfall": error(totals[1]),
        "delivered_fraction": (
            error(totals[0]) / demanded if demanded else math.nan
        ),
        "time_short": error(totals[3]),
        "met": error(totals[3]) / t,
    }
    more: dict = {}
    if tank is not None:
        shares = dict(zip(("mean_level", "empty", "full"), totals[4:] / t))
        errors.update({name: error(each) for name, each in shares.items()})
        more = {name: float(each.mean()) for name, each in shares.items()}
        more.update(
            level_times=times,
            level=levels.mean(axis=1),
            level_standard_errors=np.array([error(each) for each in levels]),
        )
    return _result(
        totals[:4].mean(axis=1),
        demanded,
        t,
        method="simulated",
        mc_samples=n,
        standard_errors=errors,
        **more,
    )


def _run_totals(recorder, asked: DemandSchedule, runs) -> np.ndarray:
    """What ``_measured`` comes to over each of the histories ``runs`` (a
    column each)."""
    t, n = runs.time_simulated_to, runs.n_simulations
    nodes = list(runs.components)
    whose, start, stop, up = _stretches(runs, nodes)
    states, which = np.unique(up, axis=0, return_inverse=True)
    which = which.ravel()
    capacities = [
        dict(zip(state.levels, state.probabilities))
        for state in recorder.evaluate(nodes, states)
    ]
    starts, ends, demands = asked.steps(t)
    edges = np.append(starts, t)
    totals = np.zeros((4, n))
    for level in np.unique([level for state in capacities for level in state]):
        chance = np.array([s.get(level, 0.0) for s in capacities])[which]
        at = chance > 0.0
        rates = _measured(np.array([level]), demands)[:, 0]
        for total, rate in zip(totals, rates):
            # What the measure has come to by each step's end, were the
            # system at this level throughout.
            so_far = np.append(0.0, np.cumsum(rate * (ends - starts)))
            spent = np.interp(stop[at], edges, so_far)
            spent -= np.interp(start[at], edges, so_far)
            total += np.bincount(whose[at], chance[at] * spent, n)
    return totals


def _stretches(
    runs, nodes: list
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The histories cut wherever a component changes: each stretch's
    simulation, start and end, and which of ``nodes`` are up in it."""
    n = runs.n_simulations
    histories = [runs.components[node]._data for node in nodes]
    # Each simulation's opening (-1), and each component's changes.
    whose = np.concatenate(
        [np.arange(n), *(h.positions[0] for h in histories)]
    )
    when = np.concatenate([np.zeros(n), *(h.times for h in histories)])
    what = np.repeat(
        np.arange(-1, len(nodes)), [n, *(h.times.size for h in histories)]
    )
    order = np.lexsort((what, when, whose))
    whose, when, what = whose[order], when[order], what[order]
    turned = np.logical_xor.accumulate(
        what[:, None] == np.arange(len(nodes)), axis=0
    )
    opening = np.flatnonzero(what < 0)
    began = np.array([h.start for h in histories], dtype=bool).T
    up = turned ^ (turned[opening] ^ began)[whose]
    until = np.append(when[1:], 0.0)
    until[np.append(opening[1:], len(when)) - 1] = runs.time_simulated_to
    lasts = until > when
    return whose[lasts], when[lasts], until[lasts], up[lasts]


def route(rbd, out: dict):
    """How ``delivery`` over a window is worked out (see
    ``analysis_routes``), given the diagram's other routes ``out``: as
    ``mission_capacity`` is, or simulated where that is refused. The long
    run's route is in its reason, and a storage's."""
    from repyability.rbd import routes as r

    nothing = r.refusal(rbd._require_capacity)
    if nothing:
        return r.refused(nothing)
    ever, window = out["capacity_distribution"], out["mission_capacity"]
    if ever.route == r.REFUSED:
        later = f"In the long run (t None) it refuses: {ever.reason}"
    else:
        later = (
            "In the long run (t None): capacity_distribution against each "
            f"demand for its share of the time, {ever.route}."
        )
        repeats = r.refusal(partial(_require_out_of_step, rbd))
        if repeats:
            later += f" Against one that repeats it refuses: {repeats}"
    simulated = out["simulate_timelines"]
    unknown = r.refusal(partial(_require_followed, rbd)) or (
        simulated.reason if simulated.route == r.REFUSED else None
    )
    if not unknown:
        later += " Through a storage, a window is simulated."
    slow = window.route != r.REFUSED and _curves.slow_over_time(rbd)
    if slow and not unknown:
        return replace(
            simulated,
            reason="Over a window: simulated histories, each state's capacity "
            "against the demand for as long as it lasts"
            f"{_curves.ASKED_FOR}. {later}",
        )
    if window.route != r.REFUSED:
        return replace(
            window,
            reason="Over a window: mission_capacity at the ends of the "
            f"demand's steps. {window.reason} {later}",
        )
    if unknown:
        return r.refused(unknown)
    return replace(
        simulated,
        reason="Over a window: simulated histories, each state's capacity "
        "against the demand for as long as it lasts, as mission_capacity "
        f"refuses: {window.reason} {later}",
    )
