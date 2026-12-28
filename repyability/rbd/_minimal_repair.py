"""A unit whose failures follow the time it has run, not its repairs.

Minimally repaired (Kijima's models with ``q = 1``), its failures are a
non-homogeneous Poisson process in its operating time, whose intensity is its
life's hazard at its age, the time it has been up, which its repairs leave as
it is (``PoissonFailures``). Repaired by Kijima I with ``q`` below 1 they are
a chain in that time (``_virtual_age.FailureTimes``). Either gives its
expected failures by the time it has run so long (``expected``), their
``rate``, and the chances of its second, third, ... failure by then
(``later``).

Repaired in no time it is up throughout, and fails as that has it
(``MinimalRepairCurve``). With repairs that take time its curve is on a grid
(``minimal_curve``), a ``GridCurve`` as a renewed unit's is, read between its
points and followed early on as that is: its first failure, which the life's
own distribution gives, is the first unit's, and its later ones
(``later_failures``) the later units'.
"""

from typing import Callable, Dict, Iterable, Iterator

import numpy as np

from repyability.utils.vectors import dot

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


def hazard_rate(life, x: np.ndarray) -> np.ndarray:
    """``life``'s hazard at each time ``x``."""
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        return np.asarray(life.hf(x), dtype=float).reshape(x.shape)


class PoissonFailures:
    """When a minimally repaired unit fails, in the time it runs: by the time
    ``a`` a Poisson number of times, of its life's cumulative hazard ``H(a)``
    on average."""

    def __init__(self, life):
        self.life = life

    def expected(self, x: np.ndarray) -> np.ndarray:
        """Its expected failures by the time it has run each ``x``."""
        return cumulative_hazard(self.life, x)

    def rate(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of the time it runs, at each ``x``."""
        return hazard_rate(self.life, x)

    def later(self, x: np.ndarray) -> Iterator[np.ndarray]:
        """The chance of its second failure by the time it has run each
        ``x``, of its third, and so on, until it is negligible."""
        from scipy.special import gammaln, pdtrc

        hazard = cumulative_hazard(self.life, x)
        finite = np.isfinite(hazard)
        most = float(hazard[finite].max()) if finite.any() else 0.0
        with np.errstate(divide="ignore"):
            log_hazard = np.log(hazard)
        # P(N(a) > k), less each P(N(a) = k) in turn: a life whose hazard is
        # infinite there has failed more than any k times.
        more = -np.expm1(-hazard)
        k = 0
        while not finite.all() or pdtrc(k, most) >= _NEGLIGIBLE:
            k += 1
            with np.errstate(invalid="ignore"):
                count = np.where(
                    finite,
                    np.exp(k * log_hazard - hazard - gammaln(k + 1.0)),
                    0.0,
                )
            more = np.maximum(more - count, 0.0)
            yield more


#: The most powers of its repair time a minimally repaired unit's curve
#: sums (see ``later_failures``): about as many failures as the unit can
#: have in the window.
_MINIMAL_TERMS = 20_000
#: The powers' sum is cut once its next term is below this.
_NEGLIGIBLE = 1e-17


def later_failures(
    later: Iterable[np.ndarray], most: np.ndarray, repair: np.ndarray
) -> np.ndarray:
    """A unit's expected failures after its first before each point of a grid
    ``k h`` from new: ``later`` gives the chances ``P(N(a) > k)``, for ``k`` =
    1, 2, ..., that it has failed more than ``k`` times once it has run each
    of the grid's times ``a``, ``most`` its expected failures after the first
    by then, and ``repair`` its repair time as a measure on them (see
    ``_lattice``).

    Each failure is followed by a repair time ``S``, independent of them all
    and of the times it runs. It has had its ``(k + 1)``-th failure by ``t``
    if the time it has run at that failure, plus the ``k`` repairs before it,
    comes by ``t``, so that, with ``G`` the repair time's distribution,

    ``E[N(t)] = sum_k integral P(N(t - s) > k) G^{*k}(ds)``,

    ``G^{*k}`` the distribution of ``k`` repairs' total. The first term, with
    no repair before the failure, is its life's own, and these the rest.

    Each term is a smooth function of the operating age integrated against
    a measure, which the grid keeps the mass and mean of in each cell
    (``_lattice``, the powers by FFT convolution): the error falls as the
    square of the step, as a renewal unit's. A term rises over the window and
    is below the one before it, so the sum is cut once one is negligible at
    the window's end.
    """
    from scipy import fft

    size = len(repair)
    length = fft.next_fast_len(2 * size - 1, real=True)
    spectrum = fft.rfft(repair, length)
    total = np.zeros(len(spectrum), dtype=complex)
    power = repair  # G^{*k}
    for k, more in enumerate(later, 1):
        if dot(more[::-1], power) < _NEGLIGIBLE:
            break
        if k > _MINIMAL_TERMS:
            raise NotImplementedError(
                f"not renewed by its repairs, it may fail more than "
                f"{_MINIMAL_TERMS} times in the window, more than its curve "
                "follows"
            )
        transformed = fft.rfft(power, length)
        total += fft.rfft(more, length) * transformed
        power = fft.irfft(spectrum * transformed, length)[:size]
    # They never fall, nor are more than with repairs in no time: beside a
    # late one, an early one is no more than the rounding.
    failures = np.minimum(fft.irfft(total, length)[:size], most)
    return np.maximum.accumulate(np.maximum(failures, 0.0))


def minimal_curve(
    failures,
    life_splits,
    repair_sf: Callable,
    repair_splits,
    step: float,
    n: int,
) -> GridCurve:
    """The curve over ``[0, n step]`` of a unit whose failures follow the
    time it has run (``failures``, of a life of quantiles ``life_splits``;
    see the module), its repairs taking a time with survival function
    ``repair_sf`` (quantiles ``repair_splits``): on the grid ``k step`` and,
    from when it can first fail, on early grids of finer steps, by the rule
    that a renewed unit's are (see ``unit_curve``)."""
    life = failures.life

    def failed(begin: float) -> Callable:
        """The CDF of its first failure, from ``begin`` on."""
        return lambda x: -np.expm1(-cumulative_hazard(life, begin + x))

    repair = repair_sf, repair_splits
    curve = _on_grid(failures, 0.0, life_splits, failed(0.0), repair, step, n)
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
        last.early = _on_grid(failures, begin, splits, first, repair, step, n)
        last = last.early
    return curve


def _on_grid(
    failures,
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
    life = failures.life
    hazard = cumulative_hazard(life, begin + t)
    ended = _ended(repair_sf)
    lattice = _lattice(*_cells(ended, t, repair_splits))
    most = failures.expected(begin + t) + np.expm1(-hazard)
    later = later_failures(
        failures.later(begin + t), np.maximum(most, 0.0), lattice
    )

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
        at_points[:-1],
        second,
        no_rate,
    )
    return curve


class MinimalRepairCurve:
    """A unit not renewed by its repairs, which take no time: it is up
    throughout, and fails as its ``failures`` have it in the time it runs
    (see the module): minimally repaired, ``H(x)`` times before ``x`` on
    average, ``H`` its life's cumulative hazard, exactly.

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

    def __init__(self, failures, scale: float, steps: int, counts: bool):
        self.failures = failures
        life = failures.life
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
        repair."""
        return _events(self.failures.expected(np.asarray(x, float)))

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time at each ``x``."""
        return self.failures.rate(np.asarray(x, dtype=float))

    def atoms(self, stop: float) -> Atoms:
        return Atoms.none()
