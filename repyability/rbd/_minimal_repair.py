"""A unit minimally repaired (Kijima's models with ``q = 1``).

Its failures are a non-homogeneous Poisson process in its operating time,
whose intensity is its life's hazard at its age, the time it has been up,
which its repairs leave as it is. Repaired in no time it is up throughout and
fails as its cumulative hazard has it (``MinimalRepairCurve``). With repairs
that take time its curve is on a grid (``minimal_curve``), a ``GridCurve`` as
a renewed unit's is, read between its points and followed early on as that is:
its first failure, which the life's own distribution gives, is the first
unit's, and its later ones (``later_failures``) the later units'.
"""

from typing import Callable, Dict

import numpy as np

from ._point_availability import (
    _EARLY_BEND,
    _EARLY_GRIDS,
    _EARLY_MOST,
    _EARLY_RATIO,
    _EARLY_STEPS,
    Atoms,
    GridCurve,
    UnitEvents,
    _atoms,
    _bend,
    _bends,
    _cells,
    _ended,
    _events,
    _fine,
    _guaranteed,
    _lattice,
    _Spectra,
    _survival_weights,
    _Term,
    _without,
    on_grid,
    repair_scale,
)


def cumulative_hazard(life, x: np.ndarray) -> np.ndarray:
    """``life``'s cumulative hazard at each time ``x`` (from its survival
    function where the model gives no hazard, or a NaN one), never below
    0."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        hazard = np.asarray(life.Hf(x), dtype=float).reshape(x.shape)
        missing = np.isnan(hazard)
        if missing.any():
            survival = np.asarray(life.sf(x[missing]), dtype=float)
            hazard[missing] = -np.log(np.clip(survival, 0.0, 1.0))
    return np.maximum(hazard, 0.0)


#: The most powers of its repair time a minimally repaired unit's curve
#: sums (see ``later_failures``): about as many failures as the unit can
#: have in the window.
_MINIMAL_TERMS = 20_000
#: The powers' sum is cut once what is left of it is below this.
_NEGLIGIBLE = 1e-17


def later_failures(hazard: np.ndarray, repair: np.ndarray) -> np.ndarray:
    """A minimally repaired unit's expected failures after its first before
    each point of a grid ``k h`` from new: ``hazard`` is its life's cumulative
    hazard ``H`` at the grid's points and ``repair`` its repair time as a
    measure on them (see ``_lattice``).

    The unit's operating age ``a`` is the time it has been up, and it
    fails at its life's hazard at that age: its failures by operating age
    ``a`` are Poisson with mean ``H(a)``, and each is followed by a repair
    time ``S``, independent of them all. Reaching operating age ``a``
    takes calendar time ``a + D(a)``, ``D(a)`` the repairs so far, a
    compound Poisson sum. The unit has had its ``(k + 1)``-th failure by
    ``t`` if the ``k + 1``-th point of its failures' Poisson process in
    operating time, plus the ``k`` repairs before it, comes by ``t``, so
    that, with ``N(a)`` the failures by operating age ``a`` and ``G`` the
    repair time's distribution,

    ``E[N(t)] = sum_k integral P(N(t - s) > k) G^{*k}(ds)``,

    ``G^{*k}`` the distribution of ``k`` repairs' total. The first term, with
    no repair before the failure, is ``1 - exp(-H(t))``, and these the rest.

    Each term is a smooth function of the operating age integrated against
    a measure, which the grid keeps the mass and mean of in each cell
    (``_lattice``, the powers by FFT convolution): the error falls as the
    square of the step, as a renewal unit's. The sum is cut once the
    failures past ``k`` are negligible (the Poisson tail at the grid's end,
    for a hazard finite throughout) or ``k`` repairs no longer fit in the
    window.
    """
    from scipy import fft
    from scipy.special import gammaln, pdtrc

    size = len(hazard)
    length = fft.next_fast_len(2 * size - 1, real=True)
    finite = np.isfinite(hazard)
    most = float(hazard[finite].max()) if finite.any() else 0.0
    with np.errstate(divide="ignore"):
        log_hazard = np.log(hazard)
    spectrum = fft.rfft(repair, length)
    # P(N(a) > k) at each grid age, less each P(N(a) = k) in turn: a life
    # whose hazard is infinite there has failed more than any k times.
    more = -np.expm1(-hazard)
    later = np.zeros(len(spectrum), dtype=complex)
    k = 0
    power = repair  # G^{*(k + 1)}
    while (
        not finite.all() or pdtrc(k, most) >= _NEGLIGIBLE
    ) and power.sum() >= _NEGLIGIBLE:
        k += 1
        if k > _MINIMAL_TERMS:
            raise NotImplementedError(
                f"minimally repaired, it may fail more than {_MINIMAL_TERMS} "
                "times in the window, more than its curve follows"
            )
        with np.errstate(invalid="ignore"):
            count = np.where(
                finite,
                np.exp(k * log_hazard - hazard - gammaln(k + 1.0)),
                0.0,
            )
        more = np.maximum(more - count, 0.0)
        transformed = fft.rfft(power, length)
        later += fft.rfft(more, length) * transformed
        power = fft.irfft(spectrum * transformed, length)[:size]
    # They never fall, nor are more than with repairs in no time: beside a
    # late one, an early one is no more than the rounding.
    most_by = np.maximum(hazard + np.expm1(-hazard), 0.0)
    failures = np.minimum(fft.irfft(later, length)[:size], most_by)
    return np.maximum.accumulate(np.maximum(failures, 0.0))


def minimal_curve(
    life, life_splits, repair_sf: Callable, repair_splits, step: float, n: int
) -> GridCurve:
    """The curve over ``[0, n step]`` of a unit of ``life`` (quantiles
    ``life_splits``) minimally repaired, its repairs taking a time with
    survival function ``repair_sf`` (quantiles ``repair_splits``): on the grid
    ``k step`` and, from when it can first fail, on early grids of finer
    steps, by the rule that a renewed unit's are (see ``unit_curve``)."""

    def failed(begin: float) -> Callable:
        """The CDF of its first failure, from ``begin`` on."""
        return lambda x: -np.expm1(-cumulative_hazard(life, begin + x))

    repair = repair_sf, repair_splits
    curve = _on_grid(life, 0.0, life_splits, failed(0.0), repair, step, n)
    begin = _guaranteed(failed(0.0), life_splits, curve.times)
    curve.start_at(begin)
    if begin > 0.0:
        n = max(n - int(begin / step), 1)
    first, splits = failed(begin), np.asarray(life_splits, float) - begin
    splits = splits[splits > 0.0]
    down, last = repair_scale(*repair), curve
    for _ in range(_EARLY_GRIDS):
        share = _fine(down, [first], step)
        if share >= 1.0 and _bend(first, step) <= _EARLY_BEND:
            break
        step, steps = step / _EARLY_RATIO, _EARLY_STEPS
        if share < 1.0:
            # To where the grid before is fine enough for the repairs left.
            reach = int(np.ceil(down.reach(share) / step))
            steps = min(max(steps, reach), _EARLY_MOST)
        n = min(_EARLY_RATIO * n, steps)
        if down.fixed is not None:
            step = on_grid(step, down.fixed)
        last.early = _on_grid(life, begin, splits, first, repair, step, n)
        last = last.early
    return curve


def _on_grid(
    life,
    begin: float,
    splits,
    failed: Callable,
    repair: tuple,
    step: float,
    n: int,
) -> GridCurve:
    """``minimal_curve`` on one grid, of the time from ``begin``, before which
    it cannot fail: ``failed`` is the CDF of its first failure."""
    repair_sf, repair_splits = repair
    # (One step more than asked for: see ``_grid_curve``.)
    n += 1
    t = step * np.arange(n + 1)
    hazard = cumulative_hazard(life, begin + t)
    ended = _ended(repair_sf)
    lattice = _lattice(*_cells(ended, t, repair_splits))
    later = later_failures(hazard, lattice)

    # Its first failure, but for one at an exact time (a dip).
    exact = _atoms(failed, splits, t[-1])
    spread = _without(failed, exact)
    _, mass, position = _cells(spread, t, splits)
    bent = mass * 3.0 * (2.0 * position - 1.0)
    first = _Term(mass, bent, repair_sf, repair_splits, spread, splits)
    # And its later ones, at a density in each cell as linear as in those
    # beside it.
    rises = np.diff(later)
    slopes = np.gradient(rises) / 2.0
    even = np.clip(slopes, -rises, rises)
    flat, slope, _ = _survival_weights(repair_sf, t, repair_splits)
    convolve = _Spectra(n + 1).convolve
    down = np.zeros(n + 1)
    for masses, slopes in (mass, bent), (rises, even):
        down[1:] += convolve(masses, flat, n)
        down[1:] += convolve(2.0 * slopes, slope, n)

    def second(x: np.ndarray) -> np.ndarray:
        """Its later failures by each time ``x`` in the first cell: about as
        the chance of a second goes."""
        by_end = hazard[1] if 0.0 < hazard[1] < np.inf else 1.0
        share = np.minimum(cumulative_hazard(life, begin + x) / by_end, 1.0)
        return later[1] * share**2

    curve = GridCurve(
        step,
        down[:-1],
        [first, _Term(rises, even, *repair)],
        lambda x: spread(x) + np.where(x < step, second(x), later[1]),
        [(jump, at, repair_sf, repair_splits) for at, jump in exact],
    )

    def no_rate():
        raise AssertionError("its grid gives its failures, not a rate")

    at_points = np.append(rises, rises[-1])
    at_points[1:-1] = 0.5 * (rises[1:] + rises[:-1])
    curve.unit_events = UnitEvents(
        t[:-1],
        failed,
        exact,
        float(repair_sf(np.zeros(1))[0]),
        later[:-1],
        _bends(later[:-1], at_points[:-1]),
        second,
        no_rate,
    )
    return curve


class MinimalRepairCurve:
    """A unit minimally repaired in no time: it is up throughout, and fails
    ``H(x)`` times before ``x`` on average, ``H`` its life's cumulative
    hazard, exactly.

    Its counts never settle (with a wearing-out life they grow ever
    faster), so it is followed to the horizon; for the integrals of its
    counts it declares a grid of ``steps`` steps over its first ``scale``
    past the life's ``offset``, whose step doubles each time that span
    does (``grids``): a piece then spans the same share of the time it
    starts at however far on it is, as many pieces for each doubling of
    the window. The offset, before which the unit cannot fail, is a break.
    ``counts`` False, only its availability is asked for, which is 1 from
    the start.
    """

    period = None

    def __init__(self, life, scale: float, steps: int, counts: bool):
        self.life = life
        self.offset = max(float(getattr(life, "gamma", 0.0) or 0.0), 0.0)
        self.scale = float(scale)
        self.steps = int(steps)
        self.counts = counts
        self.settle = np.inf if counts else 0.0

    def at(self, x: np.ndarray) -> np.ndarray:
        return np.ones(np.shape(x))

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down (in a repair) at each ``x``."""
        return np.zeros(np.shape(x))

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` between which the curve is
        smooth: its breaks."""
        return self.breaks(start, stop)

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """The offset (see ``curve_breaks``)."""
        times = np.array([self.offset]) if self.offset > 0.0 else np.empty(0)
        return times[(times >= start) & (times <= stop)]

    def grids(self) -> list:
        """Its grids (see ``curve_grids``), for its counts: to the offset
        plus ``scale`` doubled ``k`` times, a step of that time over
        ``steps``."""
        if not self.counts:
            return []
        ends = self.offset + self.scale * 2.0 ** np.arange(64)
        return [(float(end) / self.steps, float(end)) for end in ends]

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected failures before each time ``x``, each a
        repair: its life's cumulative hazard there."""
        return _events(cumulative_hazard(self.life, np.asarray(x, float)))

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at each ``x``: its life's hazard
        there."""
        with np.errstate(all="ignore"):
            hazard = self.life.hf(np.asarray(x, dtype=float))
        return np.asarray(hazard, dtype=float).reshape(np.shape(x))

    def atoms(self, stop: float) -> Atoms:
        return Atoms.none()
