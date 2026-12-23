"""How long a failure stays hidden, in the long run, in a device tested at
even intervals whose tests can miss failures and whose demands can show
them (UC-126 of this package's ``README.md``).

``_decisions`` works out a device whose failures only a test finds, each
at the next test. Here a failure of a kind no test sees, which it is with
the chance ``1 - c`` (``c`` the coverage), waits for a demand, and a demand
shows either kind: demands come at the rate ``d``, and the device is as new
from when its failure is found, which may be between two tests. How long a
failure waits then depends on where between two tests the life began.

**How it is worked out.** What happens repeats from test to test, so
``U(t)``, the chance the device is failed a time ``t`` after a test (``0 <
t <= s``, ``s`` the time in service between two), repeats too. A test
finds a failure with a chance ``q``, and demands show ``d U(u) du`` of them
at ``u``. A life begun then has ended by ``t`` if it ends within ``t - u``
past a whole number of intervals (``t - u + s`` for ``u > t``): with the
chance ``P(t - u)``, where ``P(x)`` is the sum over ``k`` of ``R(k s) - R(k
s + x)``, round again to 0 at each test. So::

    U(t) - U(0) = q P(t) + d (integral over u of U(u) [P(t - u) - P(-u)]).

``U(0)`` is just after the test, a device it put in dead on arrival (with
the chance ``1 - g``, ``g = R(0)``) failed already: it waits for the next
test or demand, as one a demand put in does.

Of the failures there when a test starts it finds the share ``rho = c a /
(1 - c + c a)``, ``a = 1 - exp(-d s)``: the kind it cannot see is there
from the intervals before too. In units of ``U(s)`` that leaves ``Y`` with
``Y(0) = 1 - g rho`` and ``Y(s) = 1``. With ``I`` its integral, the
failures of an interval are ``rho + d I`` and the time they are hidden
``I``, in the same units: each is hidden for ``I / (rho + d I)`` on
average, and a test finds ``rho / (rho + d I)`` of them.

The integral over ``u`` is a convolution round the interval, so on ``n``
even steps of ``h`` (the trapezoid rule, ``P`` counted as a half where it
falls from ``g`` to 0) a Fourier transform takes the equation apart, a
wave at a time. With ``p_k`` the transform of ``P``'s values, and ``W`` how
long a failure waits for the next test where nothing else shows it (``s (1
- g)`` and the integral of ``P``), which is ``_decisions``' own::

    I = s (1 - rho) + rho W
        + rho d h^2 (sum over k > 0 of (g^2/4 - p_k^2) / (1 - d h p_k)).

The steps are halved until Richardson's value of the last two grids agrees
with the one before it.
"""

import math
from typing import Tuple

import numpy as np

from ._two_grids import TOLERANCE, extrapolated

#: The steps between two tests of the coarsest and the finest grid.
_COARSEST, _FINEST = 8, 2**16
#: How close, as a share of it, the time hidden must be for an answer.
_CLOSE = 1e-4
#: The most tests a life is followed over.
_MOST = 1_000_000


def _ends_within(model, service: float, steps: int) -> np.ndarray:
    """``P`` at the start of each of ``steps`` even steps between two
    tests.

    The last lives, 1 in 1,000 at most, are taken to end evenly over an
    interval but for the slope of their density: of those that end from
    ``K s`` on, the share ``x + x (1 - x) s f(K s) / 2`` in the first ``x``
    of an interval (Euler and Maclaurin's sum), which leaves out a
    hundredth of what an interval's share of the lives changes by from one
    to the next."""
    from ._decisions import _survival_at

    past = np.arange(steps + 1) / steps
    total, intervals, chunk = np.zeros(steps + 1), 0, 16
    while intervals < _MOST:
        starts = np.arange(intervals, intervals + chunk)
        alive = _survival_at(model, service * (starts[:, None] + past))
        ended = alive[:, :1] - alive
        total += ended.sum(axis=0)
        intervals += chunk
        before, last = ended[-2:, -1]
        if alive[-1, -1] <= 1e-3 and abs(last - before) <= 1e-7:
            there = last + 0.5 * (last - before)
            total += past * (alive[-1, -1] + 0.5 * (1.0 - past) * there)
            return total[:-1]
        chunk = min(2 * chunk, max(2**20 // steps, 2))
    raise NotImplementedError(
        f"The tests are so close together ({service:g} in service between "
        "two) for the device's life that the sum over them is too long: "
        "test less often."
    )


def _of_a_constant_rate(rate, reveal, service, found) -> float:
    """``I`` for an exponential life: ``Y`` goes from ``1 - found`` just
    after a test towards ``settled``, at the rate ``rate + reveal``."""
    from ._decisions import _exponential_unavailability

    x = (rate + reveal) * service
    settled = 1.0 + found * math.exp(-x) / -math.expm1(-x)
    behind = _exponential_unavailability(x)
    return service * ((1.0 - found) * (1.0 - behind) + settled * behind)


def _of_any_life(model, alone, service, reveal, found) -> float:
    """``I`` for any life."""
    from ._decisions import _survival_at

    half = 0.5 * float(_survival_at(model, 0.0))

    def on_a_grid(steps: int) -> float:
        ends = _ends_within(model, service, steps)
        ends[0] = half  # where it falls from twice that to 0
        wave = np.fft.fft(ends)[1:]
        shown = reveal * service / steps
        more = np.sum((half**2 - wave**2) / (1.0 - shown * wave)).real
        more *= shown * service / steps
        return service * (1.0 - found) + found * (alone + float(more))

    steps, coarse = 2 * _COARSEST, on_a_grid(_COARSEST)
    fine = on_a_grid(steps)
    better, off = extrapolated(fine, coarse), math.inf
    while off > TOLERANCE * better and steps < _FINEST:
        steps *= 2
        coarse, fine, before = fine, on_a_grid(steps), better
        better = extrapolated(fine, coarse)
        off = abs(better - before)
    if off <= _CLOSE * better:
        return better
    raise NotImplementedError(
        f"With {service:g} in service between tests the time a failure is "
        "hidden is not settled on the finest grid there is (tests many "
        "lives apart, or demands coming many times in that time): value the "
        "tests over the time you have in mind, with failure_finding_window."
    )


def time_hidden(
    model, alone: float, service: float, reveal: float, coverage: float
) -> Tuple[float, float]:
    """``(the mean time a failure is hidden, the share the tests find)``,
    for a device of the life ``model`` in ``service`` for that long between
    tests that see the share ``coverage`` of its failures, with demands
    that show any at the rate ``reveal``, more than 0. ``alone`` is how
    long a failure waits for the next test, on average, where nothing else
    shows it."""
    from repyability.rbd._common import _constant_rate

    due = -math.expm1(-reveal * service)
    found = coverage * due / (1.0 - coverage + coverage * due)
    rate = _constant_rate(model)
    if rate is not None:
        hidden = _of_a_constant_rate(rate, reveal, service, found)
    else:
        hidden = _of_any_life(model, alone, service, reveal, found)
    failures = found + reveal * hidden
    return hidden / failures, found / failures
