"""A unit's downtime over a window by product integration (#685): the
integral of the renewal grid's own representation of its probability of
being down over each of its cells (``GridCurve._cell_downtime``), exactly,
not the trapezoid of its values at its points. Against that representation
written out here from its definition, closed forms, and values worked out
with mpmath (40 digits, recorded here). The parts of cells at a window's
ends are the integrals of what the curve reads there
(``test_grid_reading.py``)."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, RepairableRBD
from repyability.rbd._point_availability import (
    ChainDips,
    _fft_error,
    _grid_curve,
    _lag_kernels,
    _sf_moments,
    _survival_weights,
    knots,
)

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


def fft_rounding(pairs):
    """A bound on the rounding of each term of the convolutions of
    ``pairs`` (series, kernel) by FFT, summed: Percival's, ``_fft_error``
    of the transform's length (taken to the next power of two) times the
    product of the series' 2-norms (Brent and Zimmermann, Modern
    Computer Arithmetic, Theorem 3.3.2). It is stated for a complex
    radix-2 FFT, and taken for scipy's real FFT of a mixed-radix length,
    as ``_direct`` takes it."""
    total = 0.0
    for series, kernel in pairs:
        length = 1 << (len(series) + len(kernel) - 2).bit_length()
        total += (
            _fft_error(length)
            * np.linalg.norm(series)
            * np.linalg.norm(kernel)
        )
    return total


def test_the_representation_is_the_grid_s_values_at_its_points(uniform_unit):
    # At each point but 0 (whose value is the dips' alone), the
    # representation is the grid's down probability: the same sums in
    # exact arithmetic. The grid's are convolutions by FFT, each term
    # within fft_rounding of its pairs (the down time's survival weights,
    # see _survival_weights); the reference's a direct sum of n products,
    # each a few roundings off: within 4 n ulps of its absolute sum.
    curve, rep = uniform_unit
    h = float(curve.times[1])
    t = h * np.arange(len(curve.times) + 1)
    pairs = []
    for term in curve.terms:
        flat, slope, hat = _survival_weights(term.sf, t, term.splits)
        if term.slopes is None:
            pairs.append((term.weights, hat))
        else:
            pairs += [(term.weights, flat), (2.0 * term.slopes, slope)]
    fft = fft_rounding(pairs)
    n = len(curve.terms[0].weights) * len(curve.terms)
    for k in range(1, len(curve.times)):
        size, value = rep.parts(curve.times[k])
        assert abs(curve.down[k] - value) <= fft + 4 * n * EPS * size


def test_the_cells_downtimes_are_the_representation_s(uniform_unit):
    # Each cell's is the integral of the representation in exact
    # arithmetic (the cell quadrature exact for a linear survival
    # function), so the first k add up to its integral to the k-th point.
    # Their rounding: k cells' integrals summed, each a convolution by FFT
    # with the cells' kernels (within fft_rounding of its pairs), and k
    # ulps of their sum; and the reference's, a sum of at most n terms,
    # each of at most n cells of 4 Gauss points a piece: within 3 (2 n +
    # 4 m) ulps of the absolute sum, m the pieces (two a cell: split at
    # the repair's end).
    curve, rep = uniform_unit
    h = float(curve.times[1])
    edges = h * np.arange(len(curve.times) + 1)
    pairs = []
    for term in curve.terms:
        moments = _sf_moments(term.sf, edges, edges[:-1], h, term.splits)
        cell = _lag_kernels(
            np.concatenate([np.zeros((3, 1)), moments], axis=1)
        )
        if term.slopes is None:
            pairs.append((term.weights, cell[0]))
        else:
            pairs += [(term.weights, cell[1]), (term.slopes, cell[2])]
    fft = fft_rounding(pairs)
    n = len(curve.terms[0].weights) * len(curve.terms)
    m = 2 * len(curve.times)
    running = np.cumsum(curve._cell_downtime())
    for k in [1, 2, 5, 11, len(curve.times) - 1]:
        want, size = rep.integral(curve.times[k])
        bound = k * fft + (3 * (2 * n + 4 * m) + k) * EPS * size
        assert abs(running[k - 1] - want) <= bound


def test_a_chain_s_integral_is_its_reading_s():
    # A maintenance of a varying time (a Weibull's, shape 3): each dip is
    # the chance that the sum of the times before it is over and the next is
    # not, each read as a cubic on each cell of its fine grids, so two Gauss
    # points a cell integrate it exactly; both sums are of at most n of
    # the cells' parts, each a few roundings off: within 4 n ulps of the
    # sum of the values' absolute parts.
    maintenance = W([2.0, 3.0])
    chain = ChainDips(10.0, 0.5, maintenance.sf, knots(maintenance), 3)
    assert chain.fixed is None
    # The points of each sum's grids, and its chance to be over by each.
    each = [chain.sum_of(m, 0).by for m in range(1, 5)]
    sums = [(by.points(), by.at(by.points())) for by in each]
    n = sum(len(points) for points, _ in sums)
    for x in [11.0, 22.5, 31.7, 40.0, 60.0]:
        edges, size = [0.0, x], 0.0
        for k in range(1, 4):
            due, weight = chain.due(k)
            for m in (k, k + 1):
                points, over = sums[m - 1]
                fine = due + m * chain.least + points
                edges += list(fine[fine <= x])
                size += weight * np.sum(np.diff(points) * over[1:])
        want = gauss(chain.maintenance.at, np.array(edges))
        got = chain.maintenance.integral(np.array([x]))[0]
        assert abs(got - want) <= 4 * n * EPS * size
    # A fixed time: each dip is the probability of its maintenance over
    # its span, n d to (n + 1) d after its due time.
    fixed = ChainDips(10.0, 0.5, lambda s: (s < 2.0) * 1.0, [2.0], 3)
    assert fixed.fixed == 2.0
    x = np.array([5.0, 21.0, 23.0, 33.0, 50.0])
    want = np.zeros(len(x))
    for k in (1, 2, 3):
        due, weight = fixed.due(k)
        want += weight * np.clip(x - due - 2.0 * k, 0.0, 2.0)
    got = fixed.maintenance.integral(x)
    np.testing.assert_allclose(got, want, rtol=4 * EPS, atol=0)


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
