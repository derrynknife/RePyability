"""What lies past a forecast: the discounted long run of a part where its
duty keeps a steady pace (UC-87 of this package's ``README.md``).

A forecast values its dated window exactly (``failures_by_period``'s
present values). Past its end the duty plan goes on as it is, and where
it keeps a steady pace (one part with no end, no season, no specific part
or outage past the window) the part's clock runs at that pace's average:
``pace`` units of operating time a second, so a yearly rate is a rate
``r`` per unit of operating time. How far the plan's moments are from
that average (``lag``, the most a moment is ahead of or behind it over
four years of the plan) bounds what the average can move a cost's
present value by, ``exp(r_s lag) - 1`` of it.

Run to failure from the window's end, a part's discounted cost is that
of the first failure after it, then a renewal from new. With ``W`` the
time from the end ``Y`` (operating time) to the next failure, the
expected discounted cost is ``cu E[exp(-r W)] / (1 - L)``, ``L`` the
discounted chance of a new part's life (``1 - r G(0)``, Laplace's
transform of its life), and ``W`` survives ``x`` past ``Y`` when the
part in at ``Y`` (the first, from ``age``, or one renewed at ``u``)
survives to ``Y + x``::

    E[exp(-r W)] = 1 - r [G(age + Y) / R(age) + int_0^Y G(Y - u) dM(u)]

with ``G(b) = int_0^inf exp(-r x) R(b + x) dx`` and ``M`` the window's
expected failures (``NonRepairable.failures`` from ``age``).
"""

from __future__ import annotations

from datetime import timedelta
from typing import List, Tuple

import numpy as np

#: The grid ``int G(Y - u) dM(u)`` is summed on, and again on half of it
#: for its error estimate.
GRID = 2048


def steady_pace(usage, meter: str, scale: float) -> Tuple[float, float]:
    """The duty past ``usage``'s end where it keeps a steady pace: its
    average (units of operating time, the meter's reading over ``scale``,
    a second) and the most a moment of the plan is ahead of or behind
    that average (seconds). Refused, saying why, where it does not."""
    pace, lag, _ = steady_cycle(usage, meter, scale)
    return pace, lag


def steady_cycle(usage, meter: str, scale: float):
    """``steady_pace``'s pace and lag, and the plan's own cycle past the
    end: ``(seconds, operating time)`` from the end over 28 years, which
    repeat (``operating_after``)."""
    plan = usage.plan
    clock_ = usage._clock
    end = clock_.instant(usage.end, "end")
    why = _unsteady(plan, clock_, end, meter)
    if why:
        raise ValueError(
            f"The duty past the forecast's end does not keep a steady pace "
            f"({why}): the discounted long run needs one. Forecast to "
            "where the plan settles, or value the window alone."
        )
    from repyability.maintenance._shutdowns import SPAN_YEARS

    local = clock_.local(end)
    # Over 28 years weekdays fall on the same dates again: a whole number
    # of weeks and of leap years, as the dated policies take a pace.
    ahead = plan.forecast(
        local, local + timedelta(days=round(SPAN_YEARS * 365.25))
    )
    knots, values = ahead._map(meter)
    t = knots - ahead._start_s
    y = (values[0] - float(ahead._at_s(meter, ahead._start_s))) / scale
    inside = (t >= 0.0) & (t <= t[-1])
    t, y = t[inside], y[inside]
    pace = float(y[-1] / t[-1])
    if not pace > 0.0:
        raise ValueError(
            "The duty past the forecast's end runs nothing: there is no "
            "long run to value."
        )
    lag = float(np.max(np.abs(y / pace - t)))
    return pace, lag, (t, y)


def operating_after(cycle, seconds: np.ndarray) -> np.ndarray:
    """The operating time from the end to each of ``seconds`` after it,
    through the plan's own cycle repeated."""
    t, y = cycle
    whole = np.floor(np.asarray(seconds, float) / t[-1])
    return whole * y[-1] + np.interp(seconds - whole * t[-1], t, y)


def _unsteady(plan, clock_, end, meter: str) -> str:
    """Why the plan does not keep a steady pace past ``end`` ('' if it
    does)."""
    if plan.season is not None:
        return "it has a season"
    if any(b > end for _, b in _outages(plan, clock_)):
        return "an outage falls after it"
    layers = plan._layers(clock_)
    back, spec = layers.get(meter, layers.get("hours", ([], [])))
    if any(b is None or b > end for _, b, _ in spec):
        return "a specific part reaches past it"
    if any(a is not None and a > end for a, _, _ in back):
        return "a part of the plan starts after it"
    going = [(a, b, p) for a, b, p in back if b is None or b > end]
    if not going:
        return "the plan's parts all end by then"
    if len(going) > 1:
        return "another part of the plan starts after it"
    a, b, part = going[0]
    if b is not None:
        return f"{part.describe()} ends"
    if part.season is not None:
        return f"{part.describe()} has a season"
    return ""


def _outages(plan, clock_) -> List[Tuple]:
    return [
        (
            clock_.instant(a, "an outage start"),
            clock_.instant(b, "an outage end"),
        )
        for a, b in plan.outages
    ]


def _tail_g(part, rate: float, ages: np.ndarray) -> np.ndarray:
    """``G(b) = int_0^inf exp(-r x) R(b + x) dx`` at each of ``ages``: the
    part's discounted length from ``b`` (``_options._discounted_length``,
    to where the discount has fallen to ``exp(-REACH)``) times ``R(b)``,
    so nothing is taken as a difference."""
    from repyability.maintenance._options import REACH, _discounted_length

    sf = part.reliability_function
    reach = REACH / rate
    out = np.zeros(np.size(ages))
    for i, b in enumerate(np.ravel(ages)):
        alive = float(np.ravel(sf(b))[0])
        if alive > 0.0:
            out[i] = alive * _discounted_length(part, float(b), reach, rate)
    return out


def run_to_failure_beyond(part, age: float, end: float, rate: float):
    """The expected cost of ``part`` (run to failure, from ``age`` at 0)
    past the operating time ``end``, discounted to ``end`` at ``rate`` a
    unit of operating time, and how far it may be from the true one:
    ``(value, error)``."""
    cu = float(part.cu)
    R_age = float(np.ravel(part.reliability_function(age))[0])

    def summed(n: int) -> float:
        u = np.linspace(0.0, end, n + 1)
        M = np.asarray(part.failures(u[1:], age=age).expected_failures, float)
        dM = np.diff(np.r_[0.0, M])
        mid = end - (u[:-1] + u[1:]) / 2.0
        G = _tail_g(part, rate, np.r_[mid, age + end, 0.0])
        g_mid, g_end, g0 = G[:-2], G[-2], G[-1]
        waits = 1.0 - rate * (g_end / R_age + float(dM @ g_mid))
        return cu * waits / (rate * g0)

    fine, coarse = summed(GRID), summed(GRID // 2)
    # The count, off by at most dM anywhere, moves the integral of the
    # decreasing G against it by at most 2 dM G(0) (by parts), and the
    # value by cu r / (r G(0)) times that.
    error = abs(fine - coarse) + 2.0 * cu * part._failures_error(end, age)
    return fine, error


def _discounted_counts(part, age: float, a: float, b, rate: float, n: int):
    """``int_a^b exp(-r (x - a)) dM(x)`` at each of ``b`` (at least
    ``a``), ``M`` the expected failures of ``part`` from ``age`` (run to
    failure), summed on ``n`` cells to the largest ``b`` and taken
    linearly between them."""
    b = np.atleast_1d(np.asarray(b, dtype=float))
    top = float(b.max())
    if not top > a:
        return np.zeros(b.shape)
    x = np.linspace(a, top, n + 1)
    M = np.asarray(part.failures(x, age=age).expected_failures, float)
    mid = (x[:-1] + x[1:]) / 2.0
    cells = np.exp(-rate * (mid - a)) * np.diff(M)
    summed = np.r_[0.0, np.cumsum(cells)]
    return np.interp(b, x, summed)


def replacement_beyond(
    part,
    age: float,
    window_times: np.ndarray,
    end: float,
    later: np.ndarray,
    rate: float,
):
    """The expected failure cost past the operating time ``end`` of
    ``part`` replaced at ``window_times`` (in the window) and at
    ``later`` (past it, increasing), and when it fails, discounted to
    ``end`` at ``rate`` a unit of operating time; and how far it may be
    from the true one: ``(value, error)``. The stretch the window's end
    falls in goes on from the window (from new after its last
    replacement, or from ``age`` with none); each later one is from
    new."""
    cu = float(part.cu)
    times = np.asarray(window_times, dtype=float)
    cuts = np.sort(times[(times > 0.0) & (times <= end)])
    begun = float(cuts[-1]) if cuts.size else 0.0
    # As ``_value._renewals``: new from the last replacement, or from 0
    # when one is done at once, else the part from ``age``.
    renewed = cuts.size > 0 or bool(np.any(times <= 0.0))
    first_age = 0.0 if renewed else age
    ends = np.r_[later, np.inf]
    first_end = float(ends[0])
    gaps = np.diff(later)

    def summed(n: int) -> float:
        # The straddling stretch, from the window's end to the first
        # replacement past it: its count from ``begun``, discounted to
        # ``end``.
        value = _discounted_counts(
            part, first_age, end - begun, first_end - begun, rate, n
        )[0]
        if gaps.size:
            each = _discounted_counts(part, 0.0, 0.0, gaps, rate, n)
            value += float(np.exp(-rate * (later[:-1] - end)) @ each)
        return cu * value

    fine, coarse = summed(GRID), summed(GRID // 2)
    # The counts' own error: each stretch's count is off by at most its
    # grid's, over the longest stretch from new and the straddling one.
    longest = float(gaps.max()) if gaps.size else 0.0
    weights = float(np.sum(np.exp(-rate * (later[:-1] - end))))
    counted = part._failures_error(first_end - begun, first_age) + (
        part._failures_error(longest, 0.0) * weights if longest else 0.0
    )
    error = abs(fine - coarse) + 2.0 * cu * counted
    return fine, error
