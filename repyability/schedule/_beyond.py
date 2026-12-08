"""What lies past a forecast: the discounted long run of a part where its
duty keeps a steady pace (UC-80 of this package's ``README.md``).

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

import math
from datetime import timedelta
from typing import List, Tuple

import numpy as np
from scipy.integrate import quad

#: The plan's span past the window its pace is averaged over: four years,
#: a leap year's cycle.
PACE_DAYS = 1461

#: Gauss-Legendre points a cell of ``G``'s integral takes.
_GAUSS = np.polynomial.legendre.leggauss(8)

#: The grid ``int G(Y - u) dM(u)`` is summed on, and again on half of it
#: for its error estimate.
GRID = 2048


def steady_pace(usage, meter: str, scale: float) -> Tuple[float, float]:
    """The duty past ``usage``'s end where it keeps a steady pace: its
    average (units of operating time, the meter's reading over ``scale``,
    a second) and the most a moment of the plan is ahead of or behind
    that average (seconds). Refused, saying why, where it does not."""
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
    local = clock_.local(end)
    ahead = plan.forecast(local, local + timedelta(days=PACE_DAYS))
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
    return pace, lag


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


def _survival(part):
    model = part.reliability

    def sf(t):
        return np.clip(
            np.ravel(np.asarray(model.sf(t), dtype=float)), 0.0, 1.0
        )

    return sf


def _tail_g(part, rate: float, ages: np.ndarray) -> np.ndarray:
    """``G(b) = int_0^inf exp(-r x) R(b + x) dx`` at each of ``ages``
    (from 0): ``exp(r b) (J(inf) - J(b))``, ``J`` the integral of ``exp(-r
    s) R(s)`` from 0, by Gauss-Legendre on the cells between the ages and
    by quadrature past the last."""
    sf = _survival(part)
    order = np.argsort(ages)
    edges = np.r_[0.0, ages[order]]
    x, w = _GAUSS
    a, b = edges[:-1, None], edges[1:, None]
    s = (a + b) / 2.0 + (b - a) / 2.0 * x
    cells = (
        (b - a)[:, 0]
        / 2.0
        * ((np.exp(-rate * s) * sf(s.ravel()).reshape(s.shape)) @ w)
    )
    J = np.cumsum(cells)
    last = float(edges[-1])
    rest = quad(
        lambda v: math.exp(-rate * v) * float(sf(np.array([v]))[0]),
        last,
        math.inf,
        limit=200,
    )[0]
    total = float(J[-1]) + rest
    out = np.empty_like(ages, dtype=float)
    out[order] = np.exp(rate * edges[1:]) * (total - J)
    return out


def run_to_failure_beyond(part, age: float, end: float, rate: float):
    """The expected cost of ``part`` (run to failure, from ``age`` at 0)
    past the operating time ``end``, discounted to ``end`` at ``rate`` a
    unit of operating time, and how far it may be from the true one:
    ``(value, error)``."""
    cu = float(part.cu)
    sf = _survival(part)
    R_age = float(sf(np.array([age]))[0])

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
