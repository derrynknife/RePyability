"""Small helpers the ``RepairableRBD`` modules share: the check of a
horizon (the discount checks are ``repyability.value``'s), a model's
mean, survival and cumulative distribution as arrays, a constant
failure rate, the common period of inspection intervals, the repair
crews' salaries, and the shapes results take.
"""

import functools
import math
import numbers
import weakref
from fractions import Fraction
from typing import (
    Any,
    Callable,
    Iterable,
    Optional,
)

import numpy as np

from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    model_mean,
)
from repyability.utils.checks import (
    number_or_nan,
)
from repyability.value import _rates

# The discount checks are the money module's (``repyability.value``),
# kept under the names the diagram's modules import.
_discount_rate = _rates.discount_rate
_horizons = _rates.horizons
_present_horizon = _rates.present_horizon


def _keeps_virtual_age(rbd, node) -> bool:
    """Whether a component keeps a virtual age (Kijima) in a simulation:
    one repaired imperfectly (a spec's ``"repair"``), or restored only
    partly by its preventive maintenance (a ``"restoration"``). Its next
    life is drawn given that age, so a repair or a task does not renew
    it (see ``_event_loop._ImperfectComponent``)."""
    return node in rbd._imperfect or node in rbd._restoring


def _safe_mean(model) -> float:
    """A model's mean (see ``model_mean``), or NaN if it has none."""
    try:
        return model_mean(model)
    except MODEL_ERRORS:
        return float("nan")


#: Each model's constant rate (see ``_constant_rate``), kept while the
#: model lives: the checks and the chains ask for it many times over, on
#: every diagram built around the same model (a search over intervals
#: builds hundreds).
_CONSTANT_RATES: "weakref.WeakKeyDictionary[Any, Optional[float]]" = (
    weakref.WeakKeyDictionary()
)


def _old_enough(ages: np.ndarray, older_than: float) -> np.ndarray:
    """Whether units of each of ``ages`` are ``older_than`` old or more, one
    within rounding of it taken as it (put in at the last of two stops that
    far apart, say)."""
    return ages >= older_than * (1.0 - 1e-12)


def _constant_rate(model) -> Optional[float]:
    """The failure rate of a model whose rate is constant (an exponential
    life, or a Weibull of shape 1), or None."""
    try:
        return _CONSTANT_RATES[model]
    except (KeyError, TypeError):  # not kept yet, or not a model
        pass
    rate = _worked_out_rate(model)
    try:
        _CONSTANT_RATES[model] = rate
    except TypeError:  # not weakly referenced (text, say)
        pass
    return rate


def _worked_out_rate(model) -> Optional[float]:
    """See ``_constant_rate``: worked out from the model's hazard and
    survival at a few times."""
    try:
        t = model_mean(model) * np.array([0.01, 0.5, 1.0, 3.0])
        hazard = np.asarray(model.hf(t), dtype=float).ravel()
        survival = np.asarray(model.sf(t), dtype=float).ravel()
    except MODEL_ERRORS:
        return None
    rate = float(hazard[0])
    if not (np.isfinite(rate) and rate > 0.0):
        return None
    constant = np.allclose(hazard, rate, rtol=1e-9, atol=0.0)
    exponential = np.allclose(survival, np.exp(-rate * t), rtol=1e-9)
    return rate if constant and exponential else None


def _times_like(rbd, value) -> bool:
    """Whether ``value``, given where node names go, can only be times: a
    number, or numbers none of which is a node of ``rbd`` (#224)."""
    if value is None or isinstance(value, (str, bytes, bool, np.bool_)):
        return False
    if isinstance(value, numbers.Real):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuf":
            return False
        items = value.ravel().tolist()
    elif isinstance(value, (list, tuple)):
        items = list(value)
        if not items or not all(
            isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
            for v in items
        ):
            return False
    else:
        return False
    nodes = set(rbd.nodes)
    return not any(v in nodes for v in items)


def _times_first(target: str = "x"):
    """Let a repairable diagram's measure take its times first, as a
    non-repairable diagram's does (#224): a number, or numbers none of
    which is a node, given where the first argument goes (node names, or
    Fussell-Vesely's ``fv_type``) is ``target`` (its times ``x``, or a
    window's length)."""

    def decorate(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            if args and _times_like(self, args[0]):
                if kwargs.get(target) is not None:
                    raise TypeError(
                        f"{method.__name__}() was given times both first "
                        f"and as {target}=: give them once, as {target}=."
                    )
                kwargs[target] = args[0]
                args = args[1:]
            return method(self, *args, **kwargs)

        return wrapper

    return decorate


def _fixed_length(model) -> Optional[float]:
    """The length of a time that is always the same (an
    ``ExactEventTime``, say), or None."""
    try:
        mean = float(model_mean(model))
        if not (np.isfinite(mean) and mean > 0.0):
            return None
        below, above = np.asarray(
            model.ff(np.array([mean * (1.0 - 1e-9), mean * (1.0 + 1e-9)])),
            dtype=float,
        ).ravel()
    except MODEL_ERRORS:
        return None
    return mean if below <= 1e-12 and above >= 1.0 - 1e-12 else None


def _repair_rate(model) -> Optional[float]:
    """The rate of an exponential repair time, ``inf`` for an instant one
    (in no time), or None."""
    if _safe_mean(model) == 0.0:
        return math.inf
    return _constant_rate(model)


def _cdf(model) -> Callable[[np.ndarray], np.ndarray]:
    """A model's CDF, for arrays of times (0 where it gives none)."""

    def cdf(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            values = np.asarray(model.ff(x), dtype=float).reshape(x.shape)
        return np.nan_to_num(values, nan=0.0)

    return cdf


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distribution of the sum of two independent counts, with ``a``
    and ``b`` for ``0, 1, 2, ...``, its negligible tail cut."""
    from scipy.signal import fftconvolve

    out = np.maximum(fftconvolve(a, b), 0.0)
    keep = np.nonzero(out > 1e-16)[0]
    return out[: keep[-1] + 1] if keep.size else np.ones(1)


def _fleet(probabilities: np.ndarray, fleet: int) -> np.ndarray:
    """The distribution of the sum of ``fleet`` independent counts, each
    with ``probabilities`` for ``0, 1, 2, ...``."""
    total, power = np.ones(1), np.asarray(probabilities, dtype=float)
    while fleet:
        if fleet & 1:
            total = _product(total, power)
        fleet >>= 1
        if fleet:
            power = _product(power, power)
    return total / total.sum()


def _summed(counts) -> np.ndarray:
    """The distribution of the sum of independent counts, each given by its
    probabilities for ``0, 1, 2, ...``."""
    total = np.ones(1)
    for count in counts:
        total = _product(total, np.asarray(count, dtype=float))
    return total / total.sum()


def _fractions(counts: np.ndarray) -> np.ndarray:
    """The fractions of simulations with each count ``0, 1, 2, ...``."""
    counts = np.asarray(counts, dtype=np.int64)
    return np.bincount(counts) / len(counts)


def _whole(name: str, value, least: int = 1) -> int:
    """``value`` as a whole number of at least ``least``, or a
    ValueError naming it."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or int(value) != value
        or value < least
    ):
        raise ValueError(
            f"{name} must be a whole number, {least} or more; got {value!r}."
        )
    return int(value)


def _curve_points(value) -> Optional[int]:
    """``curve_points`` checked: None, or a whole number of at least 1."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"curve_points must be a whole number of grid steps, got "
            f"{value!r}."
        )
    if value < 1:
        raise ValueError(f"curve_points must be at least 1, got {value!r}.")
    return int(value)


def _horizon(horizon) -> float:
    """``horizon`` as a finite, non-negative float, or a ValueError (text
    that reads as a number too, #233)."""
    value = number_or_nan(horizon)
    if not (np.isfinite(value) and value >= 0.0):
        raise ValueError(
            f"horizon must be a finite, non-negative number, got {horizon!r}."
        )
    return value


#: How closely a discounted expected cost is worked out (#231), as a share of
#: what it is worth; and what it may lose to rounding besides, as a share of
#: what all the windows are, or of what has accrued by then if that is less.
_DISCOUNT_TOLERANCE = 1e-8
_DISCOUNT_ROUNDING = 1e-13
#: The same of each part of it (a category's, a component's), of itself.
_DISCOUNT_PARTS = 1e-6
#: The same where each window's is worked out as itself: what is too little
#: for the standard to speak of.
_DISCOUNT_LEAST = 1e-16
#: What they may all have lost to rounding, stated with how far out they are.
_DISCOUNT_LOST = 1e-12


#: The most rounds of halving its pieces: a jump of the expected cost (a
#: scheduled event's) is closed in on by a half each round.
_DISCOUNT_ROUNDS = 60


def _crew_salaries(rbd) -> float:
    """The repair crews' salaries per unit time: ``repair_crews`` crews at
    ``crew_cost_rate`` each, a cost of the system that does not depend on
    what happens in it; 0.0 when the crews are not priced."""
    rate = getattr(rbd, "crew_cost_rate", 0.0)
    return float(rbd.repair_crews) * rate if rate else 0.0


def _crew_salaries_to(rbd, ends, rate: float = 0.0) -> np.ndarray:
    """The crews' salaries from 0 to each of ``ends``, discounted at
    ``rate``: ``n c T``, or ``n c (1 - exp(-r T)) / r`` (see
    ``_crew_salaries``)."""
    ends = np.asarray(ends, dtype=float)
    paid = _crew_salaries(rbd)
    if not rate:
        return paid * ends
    return paid * -np.expm1(-rate * ends) / rate


def _discounted_accrual(
    values: Optional[Callable[[np.ndarray], np.ndarray]],
    ends: np.ndarray,
    rate: float,
    tolerance: float = _DISCOUNT_TOLERANCE,
    jumps: np.ndarray = np.array([]),
    bends: np.ndarray = np.array([]),
    since: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
):
    """The present value at 0, at the continuous ``rate``, of a cost that
    accrues as ``C``, in each of the windows that end at ``ends``, one after
    another from 0: what falls in the window from ``a`` to ``b``, discounted
    from when it does, is ``exp(-r b) (C(b) - C(a)) + r * integral_a^b
    exp(-r s) (C(s) - C(a)) ds``. The one design of an accrued cost's present
    value, for a diagram's expected cost (#231) and a schedule's forecast
    alike. ``values(times)`` is ``C`` at ``times``, as rows (several costs at
    once). Where what accrues in a window can be worked out as itself, and
    not as a difference of ``C``, which loses the digits of a little after a
    lot, ``since(times, window)`` gives it in place of ``values``: ``C(s) -
    C(a)`` at each of the times, each in the ``window`` so numbered.

    The integrals are taken by the Gauss-Kronrod (7, 15) rule on pieces (32
    from 0 to the last end, cut at each window's), and the pieces of a window
    furthest out are cut in two until how far they are out comes to within
    ``tolerance`` of what the window is worth in the first row, and to within
    ``_DISCOUNT_PARTS`` in each of the others (a cheap task's share of a
    costly unit's), for at most ``_DISCOUNT_ROUNDS`` rounds. A piece is as far
    out as its two rules differ. Where ``C`` jumps they can agree by chance
    (two jumps' errors cancel), so where the times it may jump at are known,
    in order (``jumps``), a piece with some inside is as far out as a jump of
    the whole of its rise can put it, and is cut at the middle one; elsewhere
    in halves. Nor do they say how far out they both are where the rate ``C``
    rises at changes inside a piece, so the times known to be such (``bends``)
    are pieces' ends from the start. A piece so short that money is worth the
    same throughout it, to ``tolerance``, is short enough whatever ``C`` does
    in it.

    Returns the present values (rows by windows) and how far the first row's
    can be out in all."""
    from ._mean_lifetime import _G7_W, _GK_W, _GK_X

    fall, lost = since, np.full((1, ends.size), np.inf)
    if fall is None:
        assert values is not None
        by_end = values(ends)
        by_start = np.hstack([np.zeros((len(by_end), 1)), by_end])[:, :-1]
        # A difference of ``C`` is out by a share of ``C``, which is worth
        # no more than at the window's dearer end.
        worth = np.exp(-rate * np.array([np.append(0.0, ends[:-1]), ends]))
        lost = _DISCOUNT_ROUNDING * np.abs(by_end) * worth.max(axis=0)

        def fall(times, window):
            return values(times) - by_start[:, window]

    settled = np.exp(-rate * ends) * fall(ends, np.arange(ends.size))
    # The rules' nodes, and a piece's ends, for its rise.
    nodes = np.concatenate([[-1.0], _GK_X, [1.0]])
    # The most of a jump between two of the Kronrod rule's nodes that its
    # sum has on the wrong side of it.
    misplaced = 0.5 * _GK_W.max()

    def inside(a: np.ndarray, b: np.ndarray):
        """The first of the jumps inside each piece, and the first past."""
        return np.searchsorted(jumps, a, "right"), np.searchsorted(jumps, b)

    def rules(a: np.ndarray, b: np.ndarray):
        """The window each piece is in, the pieces' integrals, as rows, and
        how far they can be out."""
        window = np.searchsorted(ends, b)
        half = 0.5 * (b - a)
        x = (0.5 * (a + b))[:, None] + half[:, None] * nodes
        fallen = fall(x.ravel(), np.repeat(window, x.shape[1]))
        fallen = fallen.reshape(-1, *x.shape)
        weight = rate * half[:, None] * np.exp(-rate * x)
        g = (weight * fallen)[:, :, 1:-1]
        found = g @ _GK_W
        error = np.abs(found - g @ _G7_W)
        first, last = inside(a, b)
        rise = np.abs(weight[:, 0] * (fallen[:, :, -1] - fallen[:, :, 0]))
        error = np.where(
            last > first, np.maximum(error, misplaced * rise), error
        )
        return window, found, error

    def in_windows(rows: np.ndarray) -> np.ndarray:
        """The pieces' in each window, a row for each of ``rows``."""
        return np.array([np.bincount(window, r, ends.size) for r in rows])

    whole = np.linspace(0.0, ends.max(initial=0.0), 33)
    bends = bends[(bends > 0.0) & (bends < whole[-1])]
    edges = np.unique(np.concatenate([whole, ends, bends]))
    a, b = edges[:-1], edges[1:]
    window, found, error = rules(a, b)
    # How closely each row is worked out.
    each = np.full((len(found), 1), max(tolerance, _DISCOUNT_PARTS))
    each[0] = tolerance
    for _ in range(_DISCOUNT_ROUNDS):
        worth = np.abs(settled + in_windows(found))
        little = _DISCOUNT_ROUNDING if since is None else _DISCOUNT_LEAST
        rounded = np.minimum(lost, little * worth.sum(axis=1)[:, None])
        allowed = each * worth + rounded
        # Cut the pieces over their share of the error their window is
        # allowed, where it has more.
        share = allowed[:, window] / np.bincount(window)[window]
        over = (in_windows(error) > allowed)[:, window] & (error > share)
        split = over.any(axis=0)
        split &= abs(rate) * (b - a) > tolerance
        if not split.any():
            break
        middle = 0.5 * (a + b)[split]
        first, last = inside(a[split], b[split])
        middle[last > first] = jumps[((first + last) // 2)[last > first]]
        halved = (
            np.concatenate([a[split], middle]),
            np.concatenate([middle, b[split]]),
        )
        more, halves, errors = rules(*halved)
        a = np.concatenate([a[~split], halved[0]])
        b = np.concatenate([b[~split], halved[1]])
        window = np.concatenate([window[~split], more])
        found = np.concatenate([found[:, ~split], halves], axis=1)
        error = np.concatenate([error[:, ~split], errors], axis=1)
    present = settled + in_windows(found)
    off = _DISCOUNT_LOST * float(np.abs(present[0]).sum())
    return present, float(error[0].sum()) + off


#: The most intervals of one schedule that a period common to several may
#: hold, for the long-run values to be averaged over it.
MOST_INTERVALS = 100_000


def _common_period(intervals: Iterable[float]) -> float:
    """The period after which schedules at these ``intervals`` repeat
    together, their least common multiple: from each one's ratio to the
    longest, so that it is the same in any unit of time."""
    intervals = sorted(set(intervals))
    longest = intervals[-1]
    ratios = [
        Fraction(x / longest).limit_denominator(MOST_INTERVALS)
        for x in intervals
    ]
    if any(
        abs(float(ratio) * longest - x) > 1e-12 * x
        for ratio, x in zip(ratios, intervals)
    ):
        raise NotImplementedError(
            f"The intervals {intervals} have no common period within "
            f"{MOST_INTERVALS:,} of the shortest, so the long-run values "
            "cannot be averaged over one: give intervals that are simple "
            "multiples of each other, or estimate the values by "
            "simulation, with availability() or cost()."
        )
    return longest * math.lcm(*(ratio.numerator for ratio in ratios))


def _sf_values(sf, x: np.ndarray) -> np.ndarray:
    """A survival function's values at ``x``, as floats in ``x``'s shape."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(sf(x), dtype=float).reshape(np.shape(x))


def _cdf_values(life, x: np.ndarray) -> np.ndarray:
    """A life's CDF at ``x``, as floats in ``x``'s shape, worked out as
    itself (#237): its own ``ff``, which keeps the digits of a small
    chance, where it has one; else one less its survival."""
    own = getattr(life, "ff", None)
    with np.errstate(divide="ignore", invalid="ignore"):
        if callable(own):
            return np.asarray(own(x), dtype=float).reshape(np.shape(x))
        return 1.0 - _sf_values(life.sf, x)


def _cdf_from(life, age: float) -> Callable:
    """The CDF of what is left of a life at ``age``, ``(F(age + s) -
    F(age)) / R(age)`` as a function of arrays ``s``, worked out as
    itself (#237): from ``F`` where it is under a half (a small chance
    keeps its digits), from ``R`` above (a large age keeps its)."""
    survive = float(_sf_values(life.sf, np.array([age]))[0])
    failed = float(_cdf_values(life, np.array([age]))[0])

    def cdf(s):
        ends = age + np.asarray(s, dtype=float)
        later = _cdf_values(life, ends)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.where(
                later <= 0.5,
                (later - failed) / survive,
                1.0 - _sf_values(life.sf, ends) / survive,
            )
        return np.clip(values, 0.0, 1.0)

    return cdf


def _matched(times: np.ndarray, at: np.ndarray, values: np.ndarray):
    """``values``, given at the times ``at``, summed at each of ``times``
    (sorted) that they fall on exactly; 0 at the others."""
    index = np.searchsorted(times, at)
    hit = index < len(times)
    hit[hit] = times[index[hit]] == at[hit]
    return np.bincount(index[hit], values[hit], len(times))


def _shaped(values: np.ndarray, t, times: np.ndarray):
    """``values``, one per time, as a float for a scalar ``t``, else in the
    shape of ``times``."""
    values = np.asarray(values, dtype=float)
    if np.ndim(t) == 0:
        return float(values[0])
    return values.reshape(times.shape)


def _squeeze_values(d: dict) -> dict:
    """Convert a dict of 1-element arrays (as produced by the base RBD
    importance helpers) to a dict of plain floats. Steady-state availability
    has no time dimension, so the repairable importances return floats."""
    return {k: float(np.asarray(v).reshape(-1)[0]) for k, v in d.items()}


def _safe_ratio(numerator, denominator):
    """Ratio that is 0 when the denominator is 0.

    Several criticality/importance measures divide by a total (system uptime,
    downtime, failures, restorations, or a union of intervals) that can
    legitimately be 0 -- e.g. when a redundant component is forced working so
    the system never fails, or a component is forced broken. With nothing to
    attribute, the measure is 0 rather than a NaN/inf (or a crash).
    """
    return numerator / denominator if denominator else 0.0
