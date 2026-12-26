"""What a mission programme's analyses give (see ``MissionProgramme``), put
together: by period and over all of them, from the counts worked out
(``_programme_exact``) or from the programmes played out
(``_programme_play``)."""

from typing import Any, Dict, Hashable, List, Optional, Tuple

import numpy as np

from repyability.rbd._programme_exact import Used
from repyability.rbd._programme_play import Plan, Tally
from repyability.rbd.results import (
    ProgrammeResult,
    ProgrammeSpares,
    SparesDemand,
)


def _shown(values: Any, alone: bool) -> Any:
    """``values``, one for each period, or, ``alone``, the only one."""
    if not alone:
        return values
    value = values[0]
    return value.item() if isinstance(value, np.generic) else value


def _at_levels(chances: np.ndarray, levels: Tuple[float, ...]) -> List[float]:
    """The count at each of the percentiles ``levels``, given the chance of
    each."""
    from repyability.maintenance._window_cost import _percentile

    counts = np.arange(len(chances))
    return [_percentile(counts, chances, q) for q in levels]


def spares(
    programme,
    plan: Plan,
    used: Dict[Hashable, Used],
    levels: Tuple[float, ...],
    alone: bool,
    errors: Optional[Dict[str, Dict[Hashable, np.ndarray]]] = None,
) -> ProgrammeSpares:
    """The parts ``used`` by period; for one horizon asked for ``alone``,
    as numbers. ``errors`` are the standard errors of simulated ones."""
    starts, ends = plan.starts, plan.ends
    alike: Dict[Hashable, List[Hashable]] = {}
    for node, part in programme.parts.items():
        alike.setdefault(part, []).append(node)

    def demand(part: Hashable, period: int, chances) -> SparesDemand:
        return SparesDemand(
            chances,
            float(ends[period] - starts[period]),
            len(programme.fleet),
            "exact" if errors is None else "simulate",
            tuple(alike[part]) if len(alike[part]) > 1 else None,
        )

    def shown(values: Any) -> Any:
        return _shown(values, alone)

    return ProgrammeSpares(
        starts=starts,
        ends=ends,
        used={p: shown(u.failures + u.planned) for p, u in used.items()},
        failures={p: shown(u.failures) for p, u in used.items()},
        planned={p: shown(u.planned) for p, u in used.items()},
        levels=levels,
        percentiles={
            p: shown(np.array([_at_levels(c, levels) for c in u.counts]))
            for p, u in used.items()
        },
        demand={
            p: shown([demand(p, j, c) for j, c in enumerate(u.counts)])
            for p, u in used.items()
        },
        method="exact" if errors is None else "simulated",
        standard_errors=(
            None
            if errors is None
            else {
                name: {part: shown(error) for part, error in by_part.items()}
                for name, by_part in errors.items()
            }
        ),
    )


def whole(used: Dict[Hashable, Used]) -> Dict[Hashable, Used]:
    """What is ``used`` over the periods together, as one period."""
    return {
        part: Used(
            u.failures.sum(keepdims=True),
            u.planned.sum(keepdims=True),
            [u.total],
            u.total,
        )
        for part, u in used.items()
    }


def together(plan: Plan) -> Plan:
    """``plan`` as one period."""
    return plan._replace(
        starts=plan.starts[:1],
        ends=plan.ends[-1:],
        period=np.zeros_like(plan.period),
        visits=[visit._replace(period=0) for visit in plan.visits],
    )


def _chances(counts: np.ndarray) -> np.ndarray:
    """The share of the programmes that has each count."""
    return np.bincount(counts.astype(np.intp)) / len(counts)


def _mean(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The mean of ``values`` over the programmes, by period, and its
    standard error."""
    error = values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return values.mean(axis=0), error


def _ratio(part: np.ndarray, of: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """How much of ``of`` is ``part``, over every programme, by period, and
    its standard error (that of a ratio of two means); NaN where there is
    none."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = part.sum(axis=0) / of.sum(axis=0)
        error = _mean(part - ratio * of)[1] / of.mean(axis=0)
    return ratio, error


def played(
    programme,
    plan: Plan,
    tally: Tally,
    levels: Tuple[float, ...],
    alone: bool,
) -> ProgrammeResult:
    """The programmes played out, by period; for one horizon asked for
    ``alone``, as numbers."""
    demanded = np.bincount(plan.period, minlength=len(plan.ends))
    length = plan.ends - plan.starts
    fleet_time = len(programme.fleet) * length
    values: Dict[str, Any] = {}
    errors: Dict[str, Any] = {}

    def keep(name: str, found: Tuple[np.ndarray, np.ndarray]) -> None:
        values[name] = _shown(found[0], alone)
        errors[name] = _shown(found[1], alone)

    flown, completed = tally["flown"], tally["completed"]
    keep("flown", _mean(flown))
    keep("completed", _mean(completed))
    keep("aborted", _mean(flown - completed))
    keep("not_flown", _mean(demanded - flown))
    with np.errstate(divide="ignore", invalid="ignore"):
        keep("flown_share", _mean(flown / demanded))
        keep("completed_share", _mean(completed / demanded))
    keep("fit_share", _mean(1.0 - tally["unfit"] / fleet_time))
    keep("waiting_share", _mean(tally["waiting"] / fleet_time))
    used: Dict[Hashable, Used] = {}
    filled: Dict[Hashable, Tuple[np.ndarray, np.ndarray]] = {}
    waited: Dict[Hashable, Tuple[np.ndarray, np.ndarray]] = {}
    of_parts: Dict[str, Dict[Hashable, np.ndarray]] = {
        name: {} for name in ("used", "failures", "planned")
    }
    for part in dict.fromkeys(programme.parts.values()):
        failures, planned = tally["failures", part], tally["planned", part]
        both = failures + planned
        if part in programme.lead_time:
            filled[part] = _ratio(both - tally["short", part], both)
            waited[part] = _mean(tally["backorders", part] / length)
        mean_failures, of_parts["failures"][part] = _mean(failures)
        mean_planned, of_parts["planned"][part] = _mean(planned)
        of_parts["used"][part] = _mean(both)[1]
        used[part] = Used(
            mean_failures,
            mean_planned,
            [_chances(column) for column in both.T],
            _chances(both.sum(axis=1)),
        )
    for name, by_part in (("fill_rates", filled), ("backorders", waited)):
        values[name] = {p: _shown(v[0], alone) for p, v in by_part.items()}
        errors[name] = {p: _shown(v[1], alone) for p, v in by_part.items()}

    def percentiles(counts: np.ndarray) -> np.ndarray:
        return _shown(
            np.array([_at_levels(_chances(c), levels) for c in counts.T]),
            alone,
        )

    return ProgrammeResult(
        starts=plan.starts,
        ends=plan.ends,
        demanded=_shown(demanded, alone),
        spares=spares(programme, plan, used, levels, alone, of_parts),
        levels=levels,
        flown_percentiles=percentiles(flown),
        completed_percentiles=percentiles(completed),
        standard_errors=errors,
        mc_samples=len(flown),
        **values,
    )
