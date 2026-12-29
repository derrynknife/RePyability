"""Batched random draws that reproduce surpyval's own sampling exactly.

surpyval draws a sample from a plain parametric model as ``qf(u) + gamma``,
taking one uniform ``u`` from numpy's global RNG per sample. Making those
draws one call at a time costs tens of microseconds of scipy/surpyval
overhead each. Taking the *same* uniforms from the global RNG in one block,
in the same order, and applying ``qf`` to the block yields the same numbers
at a fraction of the cost. (``RepairableRBD``'s simulations take their
uniforms from streams of their own instead, see ``_streams``, and turn
them into draws with the same samplers.)

:func:`inverse_sampler` returns ``None`` for any model whose sampling it
cannot reproduce exactly (nested RBDs, standby nodes, fixed-probability
models, ...), and callers then keep their original, draw-at-a-time code
path. :func:`row_sampler` extends the same idea to composite node models
(standby, repeated, load-sharing, regression and nested-RBD nodes), which
draw several uniforms per sample.

A limited-failure-population or zero-inflated surpyval model draws its
lifetimes through its own quantile function, one global uniform each:
infinite for a unit that never fails, 0 for one dead on arrival.
:func:`inverse_sampler` replays that too.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from surpyval import Parametric

from ._degradation import is_degradation
from ._from_zero import _FromZero
from ._measures import failed_by
from ._model_utils import (
    MODEL_ERRORS,
    TOLD_TO,
    by_functions,
    has_none_of,
    is_diagram_life,
    is_fixed_probability,
    is_mixture,
    model_hazard,
)
from ._point_availability import _inverted
from .helper_classes import PerfectReliability, PerfectUnreliability

Sampler = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class RowSampler:
    """A model's ``random(1)``, replayed for many samples at once.

    One ``random(1)`` call takes ``width`` uniforms from the global RNG, in a
    fixed order. ``draw`` maps an ``(n, width)`` block of uniforms -- one row
    per call, columns in that order -- to the ``n`` values those calls
    return. The block is taken row by row, so drawing it consumes the global
    RNG exactly as ``n`` successive calls would.
    """

    width: int
    draw: Callable[[np.ndarray], np.ndarray]


def column(u: np.ndarray, j: int, sampler: Sampler) -> np.ndarray:
    """``sampler`` applied to column ``j`` of a block of uniforms.

    Copied to a contiguous array first, as a single draw's uniform is, so
    that numpy's vectorised math runs the same code path."""
    return np.asarray(sampler(np.ascontiguousarray(u[:, j])), dtype=float)


def uniform_column(size: int, antithetic: bool = False) -> np.ndarray:
    """``size`` uniforms from numpy's global RNG as it stands, in
    antithetic pairs (``u`` and ``1 - u``, side by side) if asked."""
    if not antithetic:
        return np.random.random_sample(size)
    half = np.random.random_sample(size // 2)
    u = np.empty(size)
    u[0::2], u[1::2] = half, 1.0 - half
    return u


def row_sampler(model) -> Optional[RowSampler]:
    """The :class:`RowSampler` for a node model, or ``None`` if its
    ``random(1)`` cannot be replayed exactly."""
    if model is PerfectReliability:
        return RowSampler(0, lambda u: np.full(len(u), np.inf))
    if model is PerfectUnreliability:
        return RowSampler(0, lambda u: np.zeros(len(u)))
    sampler = inverse_sampler(model)
    if sampler is not None:
        return RowSampler(1, lambda u: column(u, 0, sampler))
    # Composite nodes describe their own draws.
    own = getattr(model, "_row_sampler", None)
    return own() if callable(own) else None


def drawn_lives(model, size: int) -> np.ndarray:
    """``size`` lifetimes by the ``model``'s own ``random``, from numpy's
    global RNG. A fixed probability, which surpyval draws as an event
    indicator, is a unit that fails at the start (a lifetime of 0) or never
    (``inf``), as :func:`lifetime_sampler` takes it from the same uniforms.
    """
    drawn = np.asarray(model.random(size), dtype=float).reshape(size)
    if is_fixed_probability(model):
        return np.where(drawn > 0.0, 0.0, np.inf)
    return drawn


def lifetime_sampler(model) -> Optional[RowSampler]:
    """A component's lifetimes as a :class:`RowSampler` (see
    :func:`row_sampler`), or None if they cannot be drawn in a block. A
    fixed probability, which surpyval draws as an event indicator, is a
    unit that fails at the start (a lifetime of 0) or never (``inf``)."""

    if is_fixed_probability(model):
        failure = float(np.ravel(model.ff(1.0))[0])
        return RowSampler(
            1, lambda u: np.where(u[:, 0] < failure, 0.0, np.inf)
        )
    return row_sampler(model)


def inverse_sampler(model) -> Optional[Sampler]:
    """``u -> model.random(len(u))`` for the uniforms ``u`` that call would
    draw, when the model samples by inverse transform with exactly one global
    uniform per draw; otherwise ``None``.

    This mirrors the branch of surpyval's ``Parametric.random`` that such a
    model takes, operation for operation, so the values are identical: the
    distribution's quantile function plus the offset for a plain model, and
    the model's own quantile function for a limited-failure-population or
    zero-inflated one, one with a hazard ratio, or one cut at 0.
    """
    if (
        isinstance(model, Parametric)
        and type(model).random in (Parametric.random, _FromZero.random)
        and hasattr(model.dist, "qf")
    ):
        if has_none_of(model, ("lfp_p", "f0", "hr")) and not isinstance(
            model, _FromZero
        ):
            dist, params, gamma = model.dist, model.params, model.gamma
            return lambda u: dist.qf(u, *params) + gamma
        return lambda u: np.asarray(model.qf(u), dtype=float)
    return None


def stream_sampler(model) -> Optional[Sampler]:
    """What a ``RepairableRBD``'s streams turn a model's uniforms into its
    draws with, one uniform a draw: :func:`inverse_sampler`'s, or a
    surpyval ``MixtureModel``'s quantile function (its own, precise in
    both tails from surpyval 0.25; a mixture of fixed times, which has
    none, by its survival function), or a Bayesian fit's posterior predictive's
    draw (``PosteriorPredictive._draw``), or the quantile function of a
    degradation process or of any other surpyval model taken by its
    functions (``by_functions``). None for a model that draws its own
    way.
    (A ``NonRepairableRBD``'s draws replay surpyval's own, and a mixture
    draws there as surpyval does.)"""
    from ._bayesian_life import PosteriorPredictive

    sampler = inverse_sampler(model)
    if sampler is None and is_mixture(model):
        if model.dist.name == "ExactEventTime":
            return lambda u: _inverted(model.sf, 1.0 - np.ravel(u))
        return lambda u: np.asarray(model.qf(u), dtype=float)
    if isinstance(model, PosteriorPredictive):
        # A Bayesian fit's posterior predictive: a posterior point and a
        # life from it, both from the one uniform (see its _draw).
        return model._draw
    if sampler is None and is_degradation(model):
        # A degradation process's first-passage time from its starting
        # level (#271), by its own quantile function.
        return lambda u: np.asarray(model.qf(u), dtype=float)
    if sampler is None and is_diagram_life(model):
        # A diagram's units that never fail live for ever, where its ``qf``
        # refuses the share.
        return lambda u: failed_by(model.sf, model.ff, np.ravel(u))
    if sampler is None and by_functions(model):
        # Any other surpyval model taken by its functions (#93): by its
        # own quantile function.
        return lambda u: np.asarray(model.qf(u), dtype=float)
    return sampler


def age_at(model, survival: np.ndarray) -> np.ndarray:
    """The ages at which the survival of the life ``model`` falls to each of
    ``survival``: its inverse survival function, which keeps the far tail's
    digits, or, of a life without one that works (a fixed one), the first by
    which no more are left (``inf`` for those that never fail)."""
    survival = np.ravel(survival)
    try:
        return np.ravel(model.isf(survival)).astype(float)
    except MODEL_ERRORS:
        return failed_by(model.sf, model.ff, 1.0 - survival, survival)


def age_by_hazard(model, hazard: np.ndarray) -> np.ndarray:
    """The ages at which units of the life ``model`` have spent each
    cumulative ``hazard``, however few get to them."""
    from .regression_node import _inverse_hazard

    return _inverse_hazard(lambda t: model_hazard(model, t), hazard)


def age_spent(model, hazard: np.ndarray) -> np.ndarray:
    """``age_by_hazard``, by the life's own inverse survival function
    (``age_at``) where a float holds the survival there in full
    (``TOLD_TO``)."""
    ages = age_at(model, np.exp(-hazard))
    far = np.isfinite(hazard) & (hazard > TOLD_TO)
    if far.any():
        ages[far] = age_by_hazard(model, hazard[far])
    return ages


def lives_left(
    model, age: float, u: np.ndarray, new: bool = False
) -> np.ndarray:
    """The lives left to units of the life ``model`` that work at ``age``,
    from uniforms ``u`` in (0, 1], one each: each fails once it has spent
    ``-log(u)`` more of the cumulative hazard than at its age. Those that
    are ``new``, at 0, may be dead on arrival."""
    from ._bayesian_life import PosteriorPredictive

    spent = 0.0 if new else float(model_hazard(model, age))
    if isinstance(model, PosteriorPredictive) and not model._is_closed:
        if spent <= TOLD_TO:  # each by its own point of the posterior
            return model._lives_left(age, u, new)
    with np.errstate(all="ignore"):
        return np.maximum(age_spent(model, spent - np.log(u)) - age, 0.0)


def replayed_sampler(model) -> Optional[RowSampler]:
    """What a ``model``'s lives or times are drawn by from uniforms that
    are given, where they need not be the ones that its own ``random``
    draws (common random numbers, antithetic pairs, rare events):
    :func:`lifetime_sampler`'s, or, for a model that draws its own way (a
    mixture), its quantile function at one uniform (see
    :func:`stream_sampler`). None if it has neither."""
    found, one = lifetime_sampler(model), stream_sampler(model)
    if found is None and one is not None:
        return RowSampler(1, lambda u: column(u, 0, one))
    return found
