"""A campaign's simulation (see ``Campaign``, and UC-77 of the
maintenance README): each unit's life drawn, and the legs played by
``_campaign_play.play``, whose rules they are.

The draws come from one generator seeded with ``seed``: first the life
left to each unit the campaigns start with (the places in the campaign's
order, a column of uniforms each), then, at each swap, the lives of the
units fitted (in the order ``play`` serves the places), and at each
repair window the lives of the units repaired (by member, the job under
way first, then the campaign's order). A life is drawn
through the model's inverse survival function: a unit ``a`` old fails at
the age its survival falls to ``u R(a)``, ``isf(u R(a))`` (see
``life_left``). The same seed and campaign give the same campaigns, so
nothing is kept between calls.
"""

import math
from typing import Any, Dict, Hashable, List, NamedTuple, Tuple

import numpy as np

from repyability.rbd import _campaign_play
from repyability.rbd import _montecarlo as montecarlo
from repyability.rbd._campaign_play import Place
from repyability.rbd._measures import failed_by
from repyability.rbd._mission_results import wilson_band
from repyability.rbd._mission_settings import fails_from
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    is_diagram_life,
    is_mixture,
    reached,
)

#: An estimate with its interval's ends.
Estimate = Tuple[np.ndarray, np.ndarray, np.ndarray]


class Runs(NamedTuple):
    """Simulated campaigns: for each leg, what happened in it and the
    state at its end, in each campaign."""

    size: int
    #: By member: whether every mission of the leg succeeded.
    completed: List[Dict[Hashable, np.ndarray]]
    #: By place: how many units failed there in the leg, those dead on
    #: arrival among the ones fitted in it (or as the campaign starts, in
    #: its first).
    failures: List[Dict[Place, np.ndarray]]
    #: By part: how many units the leg took from the stock.
    issued: List[Dict[Hashable, np.ndarray]]
    #: By place: whether it is failed at the leg's end.
    failed: List[Dict[Place, np.ndarray]]
    #: By place: the age of the unit fitted at the leg's end, NaN if it
    #: has failed.
    age: List[Dict[Place, np.ndarray]]
    #: By part: how many are left at the leg's end.
    stock: List[Dict[Hashable, np.ndarray]]
    #: By member: whether every repair window of the leg closed with
    #: nothing left to repair.
    ready: List[Dict[Hashable, np.ndarray]]
    #: By member: how many of the leg's missions succeeded.
    flown: List[Dict[Hashable, np.ndarray]]


def _age_at(model: Any, survival: np.ndarray) -> np.ndarray:
    """The age at which ``model``'s survival falls to ``survival``: its
    inverse survival function, which keeps the far tail's digits; that of a
    mixture or a diagram, which have none, the first by which no more are
    left (``inf`` for those that never fail); or the quantile function at one
    less, of a life read off records, whose tail is as long as they are."""
    survival = np.ravel(survival)
    if is_diagram_life(model) or is_mixture(model):
        return failed_by(model.sf, model.ff, 1.0 - survival, survival)
    if hasattr(model, "isf"):
        return np.ravel(model.isf(survival)).astype(float)
    return np.ravel(model.qf(1.0 - survival)).astype(float)


def drawable(campaign) -> None:
    """Raise unless every component's life can be drawn through its
    inverse survival function (or its quantile function)."""
    for node, model in campaign.components.items():
        try:
            drawn = _age_at(model, np.array([0.5]))
            fine = drawn.size == 1 and not math.isnan(drawn[0])
        except MODEL_ERRORS:
            fine = False
        if not fine:
            raise NotImplementedError(
                "A campaign is simulated by drawing each unit's life "
                "through its model's inverse survival function (isf) or "
                "quantile function (qf), and the model of component "
                f"{node!r} gives neither. Its exact values "
                '(method="exact") need no draws.'
            )


def life_left(model: Any, age: float, u: np.ndarray) -> np.ndarray:
    """The life left to units ``age`` old and working, from uniforms
    ``u`` in (0, 1]: each fails at the age its survival falls to ``u
    R(age)``, which past what a float tells of that is where it has spent
    ``-log(u)`` more of its cumulative hazard."""
    alive = float(np.ravel(model.sf(age))[0]) if age > 0.0 else 1.0
    if not reached(alive):
        return fails_from(model, age, -np.log(u)) - age
    with np.errstate(all="ignore"):
        fails_at = _age_at(model, u * alive)
    return np.maximum(fails_at - age, 0.0)


def simulate(campaign, size: int, seed) -> Runs:
    """``size`` campaigns from the campaign's state, seeded with
    ``seed``."""
    rng = np.random.default_rng(seed)
    fleet = campaign._fleet(campaign.state, size)
    # The units dead on arrival as the campaigns start.
    arrived: Dict[Place, np.ndarray] = {}
    for member, node in campaign._places:
        unit = campaign.members[member][node]
        if unit.alive:
            fleet.fails[member, node] = life_left(
                campaign.components[node], unit.age, 1.0 - rng.random(size)
            )
            arrived[member, node] = fleet.failed((member, node))

    def renew(place: Place, which: np.ndarray, now: float) -> np.ndarray:
        model = campaign.components[place[1]]
        return life_left(model, 0.0, 1.0 - rng.random(which.size))

    runs = Runs(size, [], [], [], [], [], [], [], [])
    for leg in campaign.legs:
        played = _campaign_play.play(
            leg, fleet, campaign._places, campaign.parts, renew
        )
        if not runs.failures:  # the first leg
            for place, dead in arrived.items():
                played.failures[place] += dead
        runs.completed.append(played.completed)
        runs.failures.append(played.failures)
        runs.issued.append(played.issued)
        runs.ready.append(played.ready)
        runs.flown.append(played.flown)
        down = {place: fleet.failed(place) for place in campaign._places}
        runs.failed.append(down)
        runs.age.append(
            {
                place: np.where(down[place], math.nan, fleet.age(place))
                for place in campaign._places
            }
        )
        runs.stock.append({p: left.copy() for p, left in fleet.stock.items()})
    return runs


def chance(happened: List[np.ndarray], confidence: float) -> Estimate:
    """The share of the campaigns in which each of ``happened`` (one
    for each leg) did, with Wilson's interval."""
    z = montecarlo.z_value(confidence)
    share = np.array([np.mean(rows) for rows in happened], dtype=float)
    low, high = wilson_band(share, len(happened[0]), z)
    return share, low, high


def mean(values: List[np.ndarray], confidence: float) -> Estimate:
    """The mean of each of ``values`` (one for each leg) over the
    campaigns in which it has a value (not NaN), with the normal
    interval; NaN where it has none."""
    z = montecarlo.z_value(confidence)
    out = np.full((3, len(values)), math.nan)
    for index, rows in enumerate(values):
        kept = np.asarray(rows, dtype=float)
        kept = kept[~np.isnan(kept)]
        if not kept.size:
            continue
        centre = float(kept.mean())
        error = (
            float(kept.std(ddof=1) / math.sqrt(kept.size))
            if (kept.size > 1)
            else 0.0
        )
        out[:, index] = centre, centre - z * error, centre + z * error
    return out[0], out[1], out[2]


def split(estimates: Dict[Any, Estimate]) -> Tuple[Dict, Dict]:
    """``estimates`` by key as the values by key, and the intervals
    (``(lower, upper)``) by key."""
    return (
        {key: found[0] for key, found in estimates.items()},
        {key: (found[1], found[2]) for key, found in estimates.items()},
    )
