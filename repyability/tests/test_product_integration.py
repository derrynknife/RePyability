"""A unit's downtime over a window by product integration (#685): the
integral of the renewal grid's own representation of its probability of
being down (``GridCurve.downtime``), exactly over whole cells and the
parts of cells at a window's ends, not the trapezoid of its values at its
points. Against that representation written out here from its
definition, closed forms, and values worked out with mpmath (40 digits,
recorded here)."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, RepairableRBD
from repyability.rbd._point_availability import ChainDips, _grid_curve

W, E = surv.Weibull.from_params, surv.Exponential.from_params
EPS = float(np.finfo(float).eps)
#: Two-point Gauss-Legendre, exact for a cubic.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(2)


def gauss(f, edges):
    """The integral of ``f`` over ``[edges[0], edges[-1]]`` by two-point
    Gauss-Legendre on each piece between ``edges``: exact for a function
    that is a cubic on each piece."""
    edges = np.unique(edges)
    a, b = edges[:-1], edges[1:]
    x = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * NODES
    return float(
        np.sum(f(x.ravel()).reshape(x.shape) @ WEIGHTS * 0.5 * (b - a))
    )


def uniform(d):
    """The survival function of a time uniform over ``[0, d]``."""
    return lambda u: np.maximum(1.0 - np.asarray(u, dtype=float) / d, 0.0)


class Representation:
    """A curve's probability of being down between its grid's points, as
    the grid holds it, written out from its definition for down times
    uniform up to their ends ``d`` (each term's ``splits``): a down
    period of a later unit started at grid point ``t_j`` is spread over
    its hat (``V`` of the triangular density on ``[-h, h]``) and down at
    ``x`` with probability ``E[sf(x - t_j - V)]``; one of the first unit
    at the linear density of its cell, ``(m + s (2 b / h - 1)) / h`` at
    ``b`` into it (``m`` its mass, ``s`` its slope). Each integrand is
    then piecewise quadratic between the hat's or cell's ends and the
    down time's start and end, so Gauss's two points on those pieces are
    exact; and the probability is piecewise cubic in ``x``, so its
    integral is exact on the pieces between all of those."""

    def __init__(self, curve):
        self.terms = curve.terms
        self.h = float(curve.times[1])

    def parts(self, x):
        """The probability of being down at ``x``, and the absolute sum
        of the parts it adds."""
        h = self.h
        total = size = 0.0
        for term in self.terms:
            d = float(term.splits[-1])

            def sf(u, term=term):
                return np.where(u < 0.0, 0.0, term.sf(np.maximum(u, 0.0)))

            for j, weight in enumerate(term.weights):
                t = j * h
                if term.slopes is None:
                    lo, hi = t - h, t + h

                    def density(s, t=t, weight=weight):
                        tri = np.maximum(1.0 - np.abs(s - t) / h, 0.0)
                        return weight * tri / h, abs(weight) * tri / h

                else:
                    lo, hi = t, t + h
                    slope = term.slopes[j]

                    def density(s, t=t, weight=weight, slope=slope):
                        shape = 2.0 * (s - t) / h - 1.0
                        return (
                            (weight + slope * shape) / h,
                            (abs(weight) + abs(slope * shape)) / h,
                        )

                if lo >= x:
                    continue
                edges = np.clip([lo, t, hi, x - d, x], lo, min(hi, x))
                for value, which in ((0, "total"), (1, "size")):
                    part = gauss(
                        lambda s, density=density, sf=sf, value=value: (
                            density(s)[value] * sf(x - s)
                        ),
                        edges,
                    )
                    if which == "total":
                        total += part
                    else:
                        size += part
        return size, total

    def integral(self, x):
        """The integral of the probability of being down from 0 to ``x``,
        and of its parts' absolute values."""
        h = self.h
        n = int(np.ceil(x / h)) + 2
        t = h * np.arange(-1, n + 1)
        ends = {float(term.splits[-1]) for term in self.terms}
        edges = np.concatenate([t] + [t + d for d in ends] + [[0.0, x]])
        edges = edges[(edges >= 0.0) & (edges <= x)]
        a = np.unique(edges)
        total = size = 0.0
        for lo, hi in zip(a[:-1], a[1:]):
            for node, weight in zip(NODES, WEIGHTS):
                point = 0.5 * (lo + hi) + 0.5 * (hi - lo) * node
                part_size, part = self.parts(point)
                total += 0.5 * (hi - lo) * weight * part
                size += 0.5 * (hi - lo) * weight * part_size
        return total, size


@pytest.fixture(
    scope="module",
    params=[(0.37, None), (2.6, None), (0.37, "maintained"), (2.6, "failed")],
)
def uniform_unit(request):
    """A Weibull unit repaired in a uniform time over ``[0, d]``, ``d``
    shorter than a step or some steps long, on a grid of 24 steps; or
    replaced at an age of 4.5 with a maintenance uniform over 1.3 steps
    (another down time, its own kernels): its probability of being down,
    or of being in a repair (its failed curve)."""
    h = 0.5
    d, maintained = request.param
    life = W([10.0, 1.5])
    extra = {}
    if maintained is not None:
        extra = dict(
            age=4.5,
            maintenance_sf=uniform(1.3 * h),
            maintenance_splits=np.array([1.3 * h]),
        )
    curve = _grid_curve(
        life.ff,
        np.array([]),
        uniform(d * h),
        np.array([d * h]),
        h,
        24,
        **extra,
    )
    if maintained == "failed":
        curve = curve.failed_curve
    elif maintained is not None:
        assert len({id(term.sf) for term in curve.terms}) == 2
    return curve, Representation(curve)


def test_the_representation_is_the_grid_s_values_at_its_points(uniform_unit):
    # At each point but 0 (whose value is the dips' alone), the
    # representation is the grid's down probability: the same sums in
    # exact arithmetic, each value a sum of n products of terms each a
    # few roundings off, so within 4 n ulps of their absolute sum.
    curve, rep = uniform_unit
    n = len(curve.terms[0].weights) * len(curve.terms)
    for k in range(1, len(curve.times)):
        size, value = rep.parts(curve.times[k])
        assert abs(curve.down[k] - value) <= 4 * n * EPS * size


def test_the_downtime_is_the_integral_of_the_representation(uniform_unit):
    # On and off the grid's points, and in the first cell. Each value is
    # the integral of the representation in exact arithmetic (the cell
    # quadrature exact for a linear survival function); its rounding,
    # and the reference's, are of sums of at most n terms, each of a
    # kernel that is a running sum of at most n cells' moments of 4
    # Gauss points a piece: within 2 (2 n + 4 m) ulps of the absolute
    # sum, m the pieces (two a cell: split at the repair's end).
    curve, rep = uniform_unit
    h = float(curve.times[1])
    n = len(curve.terms[0].weights) * len(curve.terms)
    m = 2 * len(curve.times)
    for x in [0.3 * h, h, 1.7 * h, 5.0 * h, 11.25 * h, curve.times[-1]]:
        want, size = rep.integral(x)
        got = curve.grid_downtime(np.array([x]))[0]
        assert abs(got - want) <= 2 * (2 * n + 4 * m) * EPS * size


def test_a_chain_s_integral_is_its_reading_s():
    # A maintenance of a varying time (a Weibull's, shape 3): each dip's
    # reading is a cubic on each cell of its fine grid, so two Gauss
    # points a cell integrate it exactly; both sums are of at most n of
    # the cells' parts, each a few roundings off: within 4 n ulps of the
    # sum of the values' absolute parts.
    maintenance = W([2.0, 3.0])
    chain = ChainDips(
        10.0,
        0.5,
        maintenance.sf,
        maintenance.qf(np.linspace(0.001, 0.999, 99)),
        3,
    )
    assert chain.fixed is None
    n = sum(len(window[2]) + 1 for window in chain.windows)
    size = sum(
        chain._due(k + 1)[1] * window[1] * np.abs(window[2]).sum()
        for k, window in enumerate(chain.windows)
    )
    for x in [11.0, 22.5, 31.7, 40.0, 60.0]:
        edges = [0.0, x]
        for k, (start, step, values) in enumerate(chain.windows):
            due, _ = chain._due(k + 1)
            fine = due + start + step * np.arange(-1, len(values) + 1)
            edges += list(fine[fine <= x])
        want = gauss(chain.at, np.array(edges))
        got = chain.integral(np.array([x]))[0]
        assert abs(got - want) <= 4 * n * EPS * size
    # A fixed time: each dip is the probability of its maintenance over
    # its span, n d to (n + 1) d after its due time.
    fixed = ChainDips(10.0, 0.5, lambda s: (s < 2.0) * 1.0, [2.0], 3)
    assert fixed.fixed == 2.0
    x = np.array([5.0, 21.0, 23.0, 33.0, 50.0])
    want = np.zeros(len(x))
    for k in (1, 2, 3):
        due, weight = fixed._due(k)
        want += weight * np.clip(x - due - 2.0 * k, 0.0, 2.0)
    np.testing.assert_allclose(fixed.integral(x), want, rtol=4 * EPS, atol=0)


def test_a_short_repair_s_downtime_within_its_span():
    """Its downtime against mpmath to the grid's 1e-9: the accuracy of the
    grid's values at its points that ``_point_availability``'s docstring
    states, which product integration keeps between them."""
    # #677's rarely failing unit: a rate of 1e-9 and a LogNormal(0.1,
    # 0.1) repair, whose point values read linearly were up to 1.4% off
    # within the repair's span. Its downtime to t, int_0^t sf(u) (1 -
    # e^-lam (t - u)) du, by mpmath (40 digits); a second unit adds at most
    # lam t of it; to the grid's 1e-9.
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": NonRepairable(
                E([1e-9]), surv.LogNormal.from_params([0.1, 0.1])
            )
        },
    )
    t = np.array([0.8, 1.0, 1.1, 1.3, 1.5, 3.0])
    exact = np.array(
        [
            3.199997514522540349e-10,
            4.996652869961109252e-10,
            6.0259265430435309134e-10,
            8.2104081467698253884e-10,
            1.0430295586607763867e-9,
            2.7090934624090109859e-9,
        ]
    )
    got = rbd.expected_events(t).node_downtime["u"]
    assert np.all(np.abs(got - exact) <= (1e-9 + 1e-9 * t) * exact)


def test_a_unit_starting_in_its_repair_is_down_its_repair_s_mean_to_t():
    # Down at 0 with a LogNormal(0, 1) repair under way from its start
    # (a dip, exact at any time), and a life of Weibull(1e9, 1.5): the
    # downtime to t is E[min(D, t)] = e^(1/2) Phi(ln t - 1) + t (1 -
    # Phi(ln t)), its integral by Gauss-Kronrod halved until its
    # estimate of its error, |K15 - G7|, is within 1e-10 of it
    # (_mean_lifetime.RTOL), and the later units' add at most the life's
    # F(t) of it.
    from scipy.stats import norm

    from repyability import NodeState

    life = W([1e9, 1.5])
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {"u": NonRepairable(life, surv.LogNormal.from_params([0.0, 1.0]))},
    )
    t = np.array([0.5, 5.0, 50.0, 1e4])
    state = {"u": NodeState(alive=False, down_for=0.0)}
    got = rbd.expected_events(t, state=state).node_downtime["u"]
    exact = np.exp(0.5) * norm.cdf(np.log(t) - 1.0) + t * norm.sf(np.log(t))
    assert np.all(np.abs(got - exact) <= (1e-10 + life.ff(t)) * exact)


def test_the_system_s_downtime_is_its_unavailability_s_integral():
    """The system's downtime is ``mission_unavailability``'s integral
    (#237), to its own size, not the window less its up time; the same
    totals, the averages only divided by the window and multiplied back
    (two roundings)."""
    rbd = RepairableRBD(
        [("s", "y"), ("y", "z"), ("z", "t")],
        {
            "y": NonRepairable(W([80.0, 2.5], gamma=5), E([0.5])),
            "z": NonRepairable(
                surv.LogNormal.from_params([4.0, 0.7]), W([3.0, 1.2])
            ),
        },
    )
    t = np.array([1.0, 10.0, 200.0])
    got = rbd.expected_events(t).system_downtime
    want = rbd.mission_unavailability(t) * t
    np.testing.assert_allclose(got, want, rtol=2 * EPS, atol=0.0)
