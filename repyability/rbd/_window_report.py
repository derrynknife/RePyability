"""A repairable diagram's work and cost in each of a run of consecutive
windows from its state now.

The exact counts and means over ``[0, t)`` (``expected_events``,
``expected_cost``) add over windows, so a window's own value is the
difference of the values at its two ends. The spread of a cost cannot be
differenced: it comes from simulated histories, each cut at every
window's end. The simulations of a seeded run draw the same lives
whatever the window (an unseeded call draws one seed for all its
runs), so the runs to each end are the same histories cut off there,
and a simulation's cost in a window is its cost to the window's end
less its cost to the window's start.
"""

import math
from typing import Sequence, Tuple

import numpy as np

from repyability.rbd import _curves
from repyability.rbd.results import CostByWindow, EventsByWindow
from repyability.utils.checks import real_array

#: Numerical noise below this (relative to the largest value) is shown as 0.
_NOISE = 1e-9


def window_ends(ends, width, count) -> np.ndarray:
    """The windows' end times from ``ends`` (increasing, more than 0), or
    ``count`` windows of length ``width``."""
    if ends is None:
        if width is None or count is None:
            raise ValueError(
                "Give the windows' ends, or width and count (windows of "
                "that length)."
            )
        if width is True or count is True:
            raise TypeError("width and count must be numbers.")
        width = float(real_array(width, "width"))
        if not (math.isfinite(width) and width > 0.0):
            raise ValueError(f"width must be more than 0; got {width!r}.")
        if int(count) != count or count < 1:
            raise ValueError("count must be a whole number, 1 or more.")
        return width * np.arange(1, int(count) + 1)
    if width is not None or count is not None:
        raise ValueError(
            "Give the windows' ends, or width and count, not both."
        )
    out = np.atleast_1d(real_array(ends, "ends"))
    if out.ndim != 1 or out.size == 0 or not np.all(np.isfinite(out)):
        raise ValueError(f"ends must be a list of times; got {ends!r}.")
    if out[0] <= 0.0 or np.any(np.diff(out) <= 0.0):
        raise ValueError(
            "ends must increase, the first more than 0 (the windows start "
            f"from now); got {ends!r}."
        )
    return out.astype(float)


def _between(cumulative) -> np.ndarray:
    """Each window's own value from the values at its ends, the tiny
    negatives numerics leave in a window with nothing in it set to 0."""
    values = np.diff(np.asarray(cumulative, dtype=float), prepend=0.0)
    scale = max(1.0, float(np.max(np.abs(cumulative))))
    values[(values < 0.0) & (values > -_NOISE * scale)] = 0.0
    return values


def _split_between(cumulative):
    """``_between``, or None where the split was not worked out."""
    return None if cumulative is None else _between(cumulative)


def expected_events_by_window(
    rbd, ends, width, count, state, working_nodes, broken_nodes, method
) -> EventsByWindow:
    """See ``RepairableRBD.expected_events_by_window``."""
    stops = window_ends(ends, width, count)
    total = rbd.expected_events(
        stops,
        working_nodes=working_nodes,
        broken_nodes=broken_nodes,
        method=method,
        state=state,
    )

    def per_node(table: dict) -> dict:
        return {node: _between(values) for node, values in table.items()}

    return EventsByWindow(
        starts=np.concatenate(([0.0], stops[:-1])),
        ends=stops,
        system_failures=_between(total.system_failures),
        system_planned_outages=_between(total.system_planned_outages),
        system_downtime=_between(total.system_downtime),
        node_failures=per_node(total.node_failures),
        node_corrective=per_node(total.node_corrective),
        node_preventive=per_node(total.node_preventive),
        node_inspections=per_node(total.node_inspections),
        node_downtime=per_node(total.node_downtime),
        shutdowns=_between(total.shutdowns),
        system_planned_downtime=_split_between(total.system_planned_downtime),
        system_unplanned_downtime=_split_between(
            total.system_unplanned_downtime
        ),
        node_planned_downtime=(
            None
            if total.node_planned_downtime is None
            else per_node(total.node_planned_downtime)
        ),
        node_unplanned_downtime=(
            None
            if total.node_unplanned_downtime is None
            else per_node(total.node_unplanned_downtime)
        ),
    )


def _whole_engine(
    rbd, stops, mc_samples, working_nodes, broken_nodes, state
) -> str:
    """The engine for every window's run when it is left to
    ``engine="auto"``: the one ``"auto"`` would run all of them on as
    one run to the last end, of as many simulations as simulate the time
    the windows' runs do together (see ``_runs.whole_engine``). Each
    run alone may be too short to repay loading the compiled loop where
    together they are not. It is made of what the runs are made of
    (their simulations by default, their states, their streams' plan,
    the one chooser: ``_runs.cost_samples``, ``_held_and_states``,
    ``_event_loop._stream_plan`` and ``_simulation_engine``), which
    ``test_the_choice_for_every_window_is_the_last_run_s`` holds it to.
    ``"auto"`` itself for arguments a run refuses, which the first run
    then says."""
    from . import _runs

    try:
        n = _runs.cost_samples(mc_samples)
        _runs.montecarlo.check_count(n, False, "mc_samples")
        whole = math.ceil(n * float(stops.sum()) / float(stops[-1]))
        return _runs.whole_engine(
            rbd, float(stops[-1]), whole, working_nodes, broken_nodes, state
        )
    except (ValueError, TypeError, NotImplementedError):
        return "auto"


def cost_by_window(
    rbd,
    ends,
    width,
    count,
    state,
    mc_samples,
    seed,
    engine,
    levels: Sequence[float],
    working_nodes,
    broken_nodes,
    method,
) -> CostByWindow:
    """See ``RepairableRBD.cost_by_window``."""
    stops = window_ends(ends, width, count)
    levels_t: Tuple[float, ...] = tuple(
        float(q) for q in np.atleast_1d(real_array(levels, "levels"))
    )
    if not all(0.0 <= q <= 100.0 for q in levels_t):
        raise ValueError(
            f"levels must be percentiles, 0 to 100; got {levels!r}."
        )
    from ._streams import shared_seed

    # Every run below must draw the same histories, so that a window's
    # cost is one history's cost to its end less its cost to its start:
    # left unseeded, each run drew its own, and their differences could
    # be below 0.
    seed = shared_seed(seed)

    # Where the exact methods refuse the diagram, or take long, the means are
    # the simulations' own.
    exact = None
    held = {*(working_nodes or ()), *(broken_nodes or ())}
    if not _curves.slow_over_time(rbd, held):
        try:
            exact = rbd.expected_cost(
                stops,
                working_nodes=working_nodes,
                broken_nodes=broken_nodes,
                method=method,
                state=state,
            ).mean
        except NotImplementedError:
            pass
    if engine == "auto":
        engine = _whole_engine(
            rbd, stops, mc_samples, working_nodes, broken_nodes, state
        )
    cumulative = []
    for stop in stops:
        run = rbd.cost(
            float(stop),
            working_nodes=working_nodes,
            broken_nodes=broken_nodes,
            method=method,
            mc_samples=mc_samples,
            seed=seed,
            engine=engine,
            state=state,
            control_variate=False,
            conditional=False,
        )
        cumulative.append(np.asarray(run.samples, dtype=float))
    to_end = np.vstack(cumulative)
    samples = np.diff(to_end, axis=0, prepend=0.0)
    scale = max(1.0, float(np.max(np.abs(to_end))))
    samples[(samples < 0.0) & (samples > -_NOISE * scale)] = 0.0
    return of_runs(
        stops, samples, None if exact is None else _between(exact), levels_t
    )


def of_runs(stops, samples: np.ndarray, exact, levels) -> CostByWindow:
    """The windows ending at ``stops`` from each run's cost in each
    (``samples``, windows by runs), their means ``exact`` or, with none,
    the runs' own."""
    n = samples.shape[1]
    return CostByWindow(
        starts=np.concatenate(([0.0], stops[:-1])),
        ends=stops,
        mean=samples.mean(axis=1) if exact is None else exact,
        simulated_mean=samples.mean(axis=1),
        standard_error=samples.std(axis=1, ddof=1) / math.sqrt(n),
        samples=samples,
        n_simulations=n,
        levels=levels,
        percentiles=np.percentile(samples, levels, axis=1).T,
    )
