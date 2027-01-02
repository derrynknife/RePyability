"""Epistemic (parameter) uncertainty: draws of the node models.

A node's model is estimated from data, so its parameters are uncertain.
This is *epistemic* uncertainty (about what the model is), as opposed to
the *aleatory* variability the model itself describes (when a given unit
fails). It is propagated by drawing plausible models for the uncertain
nodes, evaluating the system exactly for each draw, and summarising the
spread of the results.

RePyability does not fit models: the draws come from what the fit, done
in surpyval, already provides. A node's uncertainty is one of

- ``"fit"``: the parameters are drawn from the normal approximation of the
  fitted model's maximum-likelihood estimate (surpyval's ``covariance()``,
  the inverse of the observed information). For a surpyval distribution
  they are drawn on the log scale for a parameter that must be positive
  and the logit scale for one in (0, 1), so that every draw is valid.
  They are every parameter the fit estimated: the distribution's, and a
  limited failure population's share that ever fails (``lfp_p``) and a
  zero-inflated one's share dead on arrival (``f0``) (#267). A parameter
  that the fit put at the end of its range, to which surpyval's covariance
  gives no spread (a share, or a renewal process's restoration factor), is
  held there, as in surpyval's own Wald bounds, with a warning. An offset
  fit's draws are surpyval's refits to resampled data (its
  ``bootstrap()``, 200 refits, picked with replacement), which carry the
  offset's uncertainty too, since its covariance leaves the offset out.
  Their band is a confidence band, but at an estimated offset not a
  consistent one (Bickel and Freedman, 1981, section 6), which a warning
  says, with what to do (fix the offset when fitting); a warning says too
  how many refits had no finite maximum, failed or stopped at an
  unverified maximum, where they are rough. It is close to
  surpyval's own ``cb(method="bootstrap")``, not the same: the draws take
  a refit with no finite maximum at the estimate it reached, where
  surpyval's bounds count it at the limit it ran to, so the two differ
  where many refits have none. An offset fit whose own likelihood has no
  finite maximum (surpyval's ``maximum``) has no estimate, so what its
  draws make is not the uncertainty of one, which a warning says. Where
  surpyval
  cannot resample (a model without its data) or every refit fails, and
  in the delta method, the offset is held where it was fitted, with a
  warning saying why.
  The other fitted models a diagram takes are drawn from their
  covariance and rebuilt by surpyval's ``with_params`` (in the order of
  ``covariance_names``): a regression (a ``RegressionNode``'s model, its
  covariates kept), a Wiener or gamma degradation process, a mixture, a
  Royston-Parmar model, and a fitted repairable-unit process
  (Crow-AMSAA, Duane, HPP or generalised renewal). Each parameter is
  drawn on its own scale, as a distribution's is, within the range
  surpyval gives it (``parameter_bounds``, from 0.29). A parameter
  bounded on one side (a scale, a shape, a rate) is drawn on the log
  scale; one bounded on both, and a renewal process's restoration factor
  (which a diagram takes in [0, 1]), on the logit scale; any other (a
  regression coefficient, a location) on its own. A mixture's weights
  are drawn as their log-ratios to the last (surpyval's ``w_logits``).
  The covariance is carried to those scales by the delta method, so
  every draw is valid and none is cut off. A
  draw surpyval still refuses (where parameters are tied together, as a
  spline's are) is drawn again and counted, with a warning, and past
  ``MOST_REFUSED`` (2%) of the draws ``"fit"`` refuses.
  Nodes whose ``RegressionNode`` share one regression fit share its
  draws, each at its own covariates.
  For a Bayesian fit (a ``PosteriorPredictive``) the draws are its
  posterior itself: each a posterior point picked by its probability
  (unequal on a grid; no point left out), or from the exact family of a
  conjugate posterior, and the node in that draw the plain distribution
  at it, not the predictive. The band so drawn is a credible band;
  drawn from a covariance, a confidence band (see ``band``);
- a mapping ``{parameter name: distribution}``: each named parameter is
  drawn independently from its distribution (anything with ``qf`` or
  ``ppf``, such as a surpyval or scipy.stats distribution), the others
  kept as they are. ``error_factor`` gives the lognormal that
  probabilistic risk assessments give as a median (or a mean) and an
  error factor;
- a sequence of models (e.g. refits to bootstrap resamples, or posterior
  draws, made in surpyval): drawn with replacement.

A common-cause group's model may be uncertain too (``draw_ccf_models``):
distributions over its parameters, or a sequence of models.

The draws take their randomness from a numpy generator, or (``sampling=
"sobol"``, #200) from a scrambled Sobol sequence: each draw is one of its
points, each parameter (or choice from a list) one of its dimensions, in
the order the draws take them. Quasi-random points cover the parameters
more evenly than random ones, which shrinks the error of the summaries
over the draws, and of the Sobol indices, for the same number of draws.
"""

import contextvars
import copy
import difflib
import re
import warnings
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
)

import numpy as np

from repyability.rbd._bayesian_life import PosteriorPredictive
from repyability.rbd._model_utils import (
    MODEL_ERRORS,
    SAVE_ERRORS,
    is_mixture,
    markov_spec,
    parametric_spec,
)
from repyability.utils.checks import is_number, number_or_nan
from repyability.utils.checks import seed as check_seed
from repyability.utils.own_models import as_own
from repyability.utils.wrappers import outside_level

#: The draws of a node's model that ``"fit"`` asks for.
FIT = "fit"
#: Where the draws' randomness comes from (see the module docstring).
SAMPLINGS = ("random", "sobol")


#: The equal draws a mean's draws must be worth (see ``warn_if_few``).
ENOUGH_DRAWS = 100


def error_factor(
    ef: float,
    *,
    median: Optional[float] = None,
    mean: Optional[float] = None,
    level: float = 0.95,
):
    """The distribution of an uncertain probability or rate given as
    probabilistic risk assessments give one: a median (or a mean) and a
    lognormal error factor.

    The error factor is the 95th percentile over the median, and so the
    median over the 5th percentile: a probability with a median of 1e-3
    and an error factor of 3 lies between 3.3e-4 and 3e-3 with
    probability 0.9. The distribution is surpyval's ``LogNormal`` whose
    ``sigma`` is ``ln(ef) / z``, ``z`` being the standard normal's
    quantile at ``level`` (1.6449 at 0.95), and whose mean is ``median *
    exp(sigma ** 2 / 2)``, above the median.

    It is given to the ``*_uncertainty`` methods of a fault tree, a
    diagram or a network as any distribution of a parameter is, under the
    parameter's name: ``{"p": error_factor(3, mean=1e-3)}`` for an event
    given as a probability, ``{"failure_rate": error_factor(3,
    median=2e-6)}`` for an exponential life. It is the uncertainty of
    that number, and not a life: as an event's own model it would be read
    as a lognormal time to failure.

    Parameters
    ----------
    ef : float
        The error factor, above 1: the ``level`` percentile over the
        median.
    median : float, optional
        The number's median, positive.
    mean : float, optional
        Its mean, positive. Give one of ``median`` and ``mean``: a data
        table says which its value is, and an error factor of 10 puts
        the mean at 2.7 times the median.
    level : float, optional
        The probability that the number is at most ``ef`` times its
        median, between 0.5 and 1: by default 0.95, the usual one.

    Returns
    -------
    surpyval.Parametric
        The lognormal distribution. Its ``mean()`` is the value to give
        the event or the node itself, and its ``qf(0.05)`` and
        ``qf(0.95)`` are the ends of its 90% interval.

    Raises
    ------
    ValueError
        If ``ef`` is not above 1, if neither or both of ``median`` and
        ``mean`` are given, or if a value is out of its range.

    Examples
    --------
    A burst disk's leakage rate, from NASA's Fault Tree Handbook with
    Aerospace Applications (2002, Table 7-1): a median of 6.58e-6 an hour
    with an error factor of 15, and so a mean of 2.55e-5.

    >>> from repyability import error_factor
    >>> rate = error_factor(15, median=6.58e-6)
    >>> f"{rate.mean():.3g}"
    '2.55e-05'
    >>> [f"{rate.qf(p):.3g}" for p in (0.05, 0.95)]
    ['4.39e-07', '9.87e-05']

    Two redundant pumps fail on demand with a probability of 1e-3 (a
    mean), with an error factor of 3. One number stands for both, so they
    share its uncertainty, and the mean of the top event probability is
    ``p ** 2 * exp(sigma ** 2)``, above the 1e-6 of the point values:

    >>> from repyability import FaultTree
    >>> tree = FaultTree(
    ...     {"no flow": ("and", ["pump 1", "pump 2"])},
    ...     {"pump 1": 1e-3, "pump 2": 1e-3},
    ...     uncertainty={
    ...         ("pump 1", "pump 2"): {"p": error_factor(3, mean=1e-3)}
    ...     },
    ... )
    >>> band = tree.top_event_probability_uncertainty(
    ...     n_draws=2**14, seed=1, sampling="sobol"
    ... )
    >>> f"{band.nominal:.3g} {band.mean:.3g} {band.percentile(95):.3g}"
    '1e-06 1.56e-06 5.76e-06'
    """
    from scipy.special import ndtri
    from surpyval import LogNormal

    if not (is_number(ef) and 1.0 < float(ef) < np.inf):
        raise ValueError(
            "ef must be an error factor, a number above 1 (the 95th "
            f"percentile over the median), got {ef!r}. A number that is "
            "certain is left out of the uncertainty."
        )
    if not (is_number(level) and 0.5 < float(level) < 1.0):
        raise ValueError(
            "level must be the probability that the number is at most ef "
            f"times its median, above 0.5 and below 1, got {level!r}."
        )
    if (median is None) == (mean is None):
        raise ValueError(
            "Give one of median= and mean=, the value the error factor is "
            "about: a data table says which its value is, and a "
            "lognormal's mean is above its median."
        )
    name, value = "median", median
    if value is None:
        name, value = "mean", mean
    at = number_or_nan(value)
    if not 0.0 < at < np.inf:
        raise ValueError(
            f"{name} must be a positive, finite number, got {value!r}."
        )
    sigma = float(np.log(float(ef)) / ndtri(float(level)))
    mu = float(np.log(at))
    if mean is not None:
        mu -= sigma**2 / 2.0
    return LogNormal.from_params([mu, sigma])


def check_sampling(sampling) -> str:
    """``sampling``, checked: one of ``SAMPLINGS``."""
    if sampling not in SAMPLINGS:
        raise ValueError(
            f"sampling must be one of {list(SAMPLINGS)}, got {sampling!r}."
        )
    return sampling


class Counter:
    """Stands in for a generator, to count the dimensions a set of draws
    takes (one for each column of normals or uniforms, and each choice
    from a list), with the shapes a numpy generator gives."""

    def __init__(self):
        self.dimensions = 0

    def standard_normal(self, shape) -> np.ndarray:
        n, k = shape
        self.dimensions += k
        return np.zeros((n, k))

    def random(self, n) -> np.ndarray:
        self.dimensions += 1
        return np.full(n, 0.5)

    def integers(self, high, size) -> np.ndarray:
        self.dimensions += 1
        return np.zeros(size, dtype=int)


class SobolPoints:
    """A scrambled Sobol sequence's points (rows of ``table``), handed out
    a dimension at a time as the draws take them, in the shapes a numpy
    generator gives: normals through the normal quantile function, and a
    choice from a list as the uniform's share of it."""

    def __init__(self, table: np.ndarray):
        # Kept off 0 and 1, where a quantile function is infinite.
        self.table = np.clip(table, 2.0**-53, 1.0 - 2.0**-53)
        self.used = 0

    def _take(self, k: int) -> np.ndarray:
        if self.used + k > self.table.shape[1]:
            raise RuntimeError("The draws took more dimensions than counted.")
        out = self.table[:, self.used : self.used + k]  # noqa: E203
        self.used += k
        return out

    def standard_normal(self, shape) -> np.ndarray:
        from scipy.special import ndtri

        n, k = shape
        return ndtri(self._take(k)[:n])

    def random(self, n) -> np.ndarray:
        return self._take(1)[:n, 0].copy()

    def integers(self, high, size) -> np.ndarray:
        u = self._take(1)[:size, 0]
        return np.minimum((u * high).astype(int), int(high) - 1)


def check_draws(n_draws) -> int:
    """``n_draws``, checked: a positive integer."""
    if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)):
        raise ValueError(f"n_draws must be an integer, got {n_draws!r}.")
    if n_draws < 1:
        raise ValueError(f"n_draws must be at least 1, got {n_draws}.")
    return int(n_draws)


def warn_if_few(samples: np.ndarray, what: str) -> None:
    """Warn if the mean of the draws ``samples`` (one to a row) rests on so
    few of them that its standard error cannot be believed.

    A quantity that is lognormal (a cut set of events with wide error
    factors) has most of its mean in draws seldom made, and until many of
    those are made neither the mean nor its standard error has settled.
    Draws are worth their sum squared over the sum of their squares in
    equal ones (Kish's effective number): under ``ENOUGH_DRAWS`` of them,
    and a quarter of the draws made, a lognormal's sample mean is more than
    five of its standard errors off often enough to say so."""
    total = np.sum(samples, axis=0) ** 2
    squares = np.sum(np.square(samples), axis=0)
    worth = np.min(total[squares > 0] / squares[squares > 0], initial=np.inf)
    if worth < min(ENOUGH_DRAWS, len(samples) / 4):
        warnings.warn(
            f"The mean of the {what} rests on few of the {len(samples)} "
            f"draws: they are worth {worth:.0f} equal ones, so it may be "
            "off by more than its standard error (mean_se) says. Take more "
            "draws (n_draws), with sampling='sobol'. The median and the 5th "
            "and 95th percentiles do not rest on them.",
            stacklevel=outside_level(),
        )


def draw_with(
    draw: Callable[[int, Any], Any],
    n_draws: int,
    seed,
    sampling: str = "random",
    paired: bool = False,
    join: Optional[Callable[[Any, Any], Any]] = None,
) -> Any:
    """``draw(n, source)``'s draws, ``n_draws`` of them, with their
    randomness from ``seed``: ``sampling="random"``, numpy's generator;
    ``"sobol"``, the points of a scrambled Sobol sequence, the dimensions
    the draws take counted first (see the module docstring). ``paired``:
    two independent sets of ``n_draws``, one after the other, for the
    Sobol indices: one draw of twice as many, or, from the Sobol points,
    two draws from dimensions of their own, put together by ``join``."""
    return gathered(
        lambda: _draw_with(draw, n_draws, seed, sampling, paired, join)
    )


def _draw_with(draw, n_draws, seed, sampling, paired, join) -> Any:
    check_sampling(sampling)
    rng = np.random.default_rng(check_seed(seed))
    if sampling == "random":
        return draw(2 * n_draws if paired else n_draws, rng)
    counter = Counter()
    with warnings.catch_warnings():
        # A count of the dimensions: whatever it warns, the draws
        # themselves warn again, once.
        warnings.simplefilter("ignore")
        draw(1, counter)
    width = counter.dimensions
    table = sobol_table(n_draws, 2 * width if paired else width, rng)
    first = draw(n_draws, SobolPoints(table[:, :width]))
    if not paired:
        return first
    assert join is not None
    return join(first, draw(n_draws, SobolPoints(table[:, width:])))


def sobol_table(n: int, dimensions: int, rng) -> np.ndarray:
    """``n`` points of a scrambled Sobol sequence in ``dimensions``
    dimensions, scrambled by ``rng`` (numpy's generator). Its balance is
    best for a power of 2 points; others are taken as they come."""
    if dimensions == 0:
        return np.empty((n, 0))
    from scipy.stats import qmc

    engine = qmc.Sobol(dimensions, scramble=True, seed=rng)
    with warnings.catch_warnings():
        # The warning that n is not a power of 2.
        warnings.simplefilter("ignore", UserWarning)
        return engine.random(n)


def _spec(model, label: str):
    """The model's parameters (``parametric_spec``), or a ValueError for a
    model whose parameters cannot be redrawn."""
    if is_mixture(model):
        # Its dist is its components' alone (#227).
        raise ValueError(
            f"{label}: its model is a surpyval MixtureModel, whose "
            "parameters are its components' and their weights, which are "
            "not drawn one by one: give 'fit', which draws them together "
            "from the fit's covariance, or a list of alternative models "
            "(fitted to resampled data, say)."
        )
    if isinstance(model, PosteriorPredictive):
        raise ValueError(
            f"{label}: its model is a Bayesian fit, whose parameters are "
            "its posterior, not values to redraw one by one: give 'fit', "
            "which draws from the posterior itself, or a list of models."
        )
    spec = parametric_spec(model) or markov_spec(model)
    if spec is None:
        raise ValueError(
            f"{label}: its model has no parameters to draw (it is not a "
            "surpyval parametric distribution). Give a list of alternative "
            "models instead."
        )
    return spec


class _Scale:
    """A parameter's map to an unbounded scale: log for a parameter bounded
    on one side, logit for one bounded on both, the identity for an
    unbounded one."""

    def __init__(self, lower: Optional[float], upper: Optional[float]):
        self.lower, self.upper = lower, upper

    def forward(self, v):
        a, b = self.lower, self.upper
        if a is None and b is None:
            return v
        if b is None:
            return np.log(v - a)
        if a is None:
            return np.log(b - v)
        return np.log((v - a) / (b - v))

    def slope(self, v) -> float:
        a, b = self.lower, self.upper
        if a is None and b is None:
            return 1.0
        if b is None:
            return 1.0 / (v - a)
        if a is None:
            return -1.0 / (b - v)
        return (b - a) / ((v - a) * (b - v))

    def inverse(self, z):
        a, b = self.lower, self.upper
        if a is None and b is None:
            return z
        if b is None:
            return a + np.exp(z)
        if a is None:
            return b - np.exp(z)
        return a + (b - a) / (1.0 + np.exp(-z))


#: How near to an end of its range a repair model's restoration factor is
#: on it, and has no variance (surpyval's).
ON_THE_EDGE = 1e-6


def _at_end(value: float, lower, upper) -> bool:
    """Whether a parameter is on, or past, an end of its range (None for
    no end), where it has no normal approximation."""
    return (lower is not None and value <= lower) or (
        upper is not None and value >= upper
    )


#: What a band leaves out where a share is held at the end of its range
#: (``_warn_held``), and when to fit the model without that share.
SHARES_HELD = {
    "lfp_p": (
        " (that some units may never fail)",
        " (lfp=True) if every unit fails in the end",
    ),
    "f0": (
        " (that some units may be dead on arrival)",
        " (zi=True) if none is dead on arrival",
    ),
}


def _warn_held(names: List[str], values: List[float], label: str) -> None:
    """Say that the parameters ``names`` of a fit are held at ``values``,
    where the fit put them, the ends of their ranges; not with an empty
    ``label`` (``is_fit``, which only asks whether a model can be
    drawn)."""
    if not label:
        return
    for name, value in zip(names, values):
        others, unless = SHARES_HELD.get(name, ("", ""))
        warnings.warn(
            f"{label}: its fit puts {name} at the end of its range "
            f"({float(value):g}), where surpyval's parameter covariance "
            "gives it no spread. The draws hold it there, so their band "
            f"leaves out its other values{others}. Fit the model without "
            f"it{unless}, or give a list of models (refits to resampled "
            "data, say).",
            stacklevel=outside_level(),
        )


def _fit_covariance(model, label: str, held: Optional[Tuple[str, str]] = None):
    """The fitted model's parameters (``parametric_spec``) and, of those
    its uncertainty varies, their positions, covariance (surpyval's
    ``covariance()``) and bounds, checked; with ``held`` (why, and what to
    do instead), a warning that an estimated offset is held where it was
    fitted. A share that the fit put at the end of its range, to which the
    covariance gives no spread, is not varied, with a warning
    (``_warn_held``)."""
    spec = _spec(model, label)
    try:
        covariance = covariance_of(model, label)
    except TooFewUnits:
        raise
    except (AttributeError, TypeError, ValueError):
        covariance = None
    if covariance is None:
        why, instead = "", "Fit it with surpyval"
        way = _another_way(model)
        if _by_likelihood(model):
            why = (
                " (its fit stopped at no maximum of the likelihood, or it "
                "was saved without it)"
            )
            instead = "Fit it to more data, or with a parameter fixed"
        elif way is not None:
            why = f" (it was fitted another way, {way!r})"
            instead = "Fit it by maximum likelihood (how='MLE')"
        raise ValueError(
            f"{label}: 'fit' draws from the fitted model's parameter "
            "covariance (surpyval's covariance(), from a maximum-likelihood "
            f"fit), which this model does not have{why}. {instead}, or "
            "give distributions over its parameters or a list of models."
            + ("" if held is None or not _resampled(model) else f" {held[1]}")
        )
    covariance = np.atleast_2d(np.asarray(covariance, dtype=float))
    params = np.asarray(spec.params, dtype=float)
    k = len(params)
    if covariance.shape != (k, k) or not np.all(np.isfinite(covariance)):
        raise ValueError(
            f"{label}: the fitted model's parameter covariance is not a "
            f"finite {k} x {k} matrix; give distributions over its "
            "parameters or a list of models instead."
        )
    varied, ends = [], []
    for j, ((lower, upper), value) in enumerate(zip(spec.bounds, params)):
        if not _at_end(value, lower, upper):
            varied.append(j)
        elif not covariance[j].any():
            ends.append(j)
        else:
            raise ValueError(
                f"{label}: a fitted parameter, {float(value)!r}, is on the "
                f"edge of its range ({lower}, {upper}), so it has no normal "
                "approximation there; give distributions over its "
                "parameters or a list of models instead."
            )
    _warn_held([spec.names[j] for j in ends], list(params[ends]), label)
    if held is not None and _offset_estimated(model):
        why, instead = held
        warnings.warn(
            f"{label}: its model was fitted with an offset, gamma = "
            f"{spec.extras.get('gamma')!r}, which surpyval's parameter "
            f"covariance leaves out; {why}, so the offset is held where it "
            f"was fitted and the spread drawn is too narrow. {instead}",
            stacklevel=outside_level(),
        )
    return (
        spec,
        varied,
        covariance[np.ix_(varied, varied)],
        [spec.bounds[j] for j in varied],
    )


#: The refits an offset fit's draws are picked from (surpyval's
#: ``bootstrap()``, whose own default is more from 0.36), and their seed:
#: fixed, so that the refits are the same at every call (surpyval keeps
#: them on the model).
BOOTSTRAP_REFITS, BOOTSTRAP_SEED = 200, 0


def _is_distribution(model) -> bool:
    """Whether ``model`` is a surpyval distribution's fit (or one built
    from parameters), whose draws are made on each parameter's scale (see
    the module docstring); not a mixture, a Bayesian fit or another
    model."""
    return (
        not is_mixture(model)
        and not isinstance(model, PosteriorPredictive)
        and parametric_spec(model) is not None
    )


def _fit_draws(model, n: int, rng: np.random.Generator, label: str) -> list:
    if not _is_distribution(model):
        return _rebuilt_draws(model, n, rng, label)
    if getattr(model, "offset", False) and n > 0:
        _warn_no_estimate(model, label)
        refits, held = _bootstrap(model, label)
        if refits:
            return [refits[i] for i in rng.integers(len(refits), size=n)]
        return _covariance_draws(model, n, rng, label, held)
    if n == 0 and _resampled(model):
        return []  # drawn from its refits, which need no covariance
    return _covariance_draws(model, n, rng, label)


#: What surpyval calls a fit to data that is not by maximum likelihood: by a
#: probability plot, least squares, product of spacings or moments.
OTHER_WAYS = ("MPP", "MSE", "MPS", "MOM")


def _another_way(model) -> Optional[str]:
    """Which of ``OTHER_WAYS``, that give no covariance, surpyval fitted
    ``model`` by (a distribution's ``method``, a regression's ``how``), or
    None."""
    fit = fitted_object(model)
    for name in ("method", "how"):
        way = getattr(fit, name, None)
        if isinstance(way, str) and way in OTHER_WAYS:
            return way
    return None


def _by_likelihood(model) -> bool:
    """Whether surpyval fitted ``model`` by maximum likelihood. (Its
    ``maximum`` alone does not say: from 0.37 a fit by product of spacings
    may be ``"verified"`` too.)"""
    maximum = getattr(fitted_object(model), "maximum", None)
    return (
        maximum not in (None, "not applicable", "unknown")
        and _another_way(model) is None
    )


def _resampled(model) -> bool:
    """Whether ``"fit"`` draws ``model`` from surpyval's refits of it to
    resampled data, and so needs no covariance: an offset fit by maximum
    likelihood that has its data."""
    return (
        bool(getattr(model, "offset", False))
        and _by_likelihood(model)
        and _data(model) is not None
    )


#: What surpyval's ``maximum`` says of a fit whose likelihood has none, and
#: of one whose search did not reach a point shown to be one.
NO_FINITE_MAXIMUM, UNVERIFIED = "no finite maximum", "unverified"


#: The labels of the offset fits with no finite maximum drawn in the
#: call under way (``gathered``), said in one warning at its end; None
#: outside a call. A context's own, so a call on one thread gathers only
#: its own draws (#216).
_NO_ESTIMATE: contextvars.ContextVar[Optional[List[str]]] = (
    contextvars.ContextVar("_NO_ESTIMATE", default=None)
)


def gathered(run: Callable[[], Any]) -> Any:
    """``run()``, the draws of one call, with the offset fits it draws
    whose likelihood has no finite maximum said in one warning at its end
    (``_warn_no_estimates``), naming them all. Within a call already
    gathering (a method whose draws and delta method each gather), the
    outermost call's one warning says them."""
    if _NO_ESTIMATE.get() is not None:
        return run()
    found: List[str] = []
    token = _NO_ESTIMATE.set(found)
    try:
        out = run()
    finally:
        _NO_ESTIMATE.reset(token)
    _warn_no_estimates(found)
    return out


def _warn_no_estimate(model, label: str) -> None:
    """Note, for the call under way (``gathered``), or else warn now,
    that ``model``, an offset fit drawn as ``label``, has a likelihood
    with no finite maximum (surpyval's ``maximum``)."""
    if getattr(model, "maximum", None) != NO_FINITE_MAXIMUM:
        return
    found = _NO_ESTIMATE.get()
    if found is not None:
        found.append(label)
    else:
        _warn_no_estimates([label])


def _warn_no_estimates(labels: List[str]) -> None:
    """One warning naming the offset fits (by their labels) whose
    likelihood has no finite maximum: their parameters are where the
    fit's search stopped, not an estimate, so what their draws make is not
    the uncertainty of an estimate (surpyval's ``bootstrap()`` says so of
    its refits, from inside this package; ``MODEL_CAUTION``)."""
    labels = list(dict.fromkeys(labels))
    if not labels:
        return
    which = (
        labels[0]
        if len(labels) == 1
        else f"{len(labels)} models ({'; '.join(labels)})"
    )
    warnings.warn(
        f"{which}: fitted with an offset, and the likelihood has no finite "
        "maximum (surpyval's maximum says so: a parameter runs off to a "
        "limit of its range), so the parameters are where the fit's search "
        "stopped, not an estimate, and the spread the 'fit' draws make "
        "(from surpyval's refits to resampled data, or the covariance) is "
        "not the uncertainty of an estimate. Fix the offset when fitting "
        "(surpyval's fixed={'gamma': value}), or give that uncertainty "
        "another way: distributions over the parameters, or a list of "
        "models.",
        stacklevel=outside_level(),
    )


def _offset_estimated(model) -> bool:
    """Whether ``model``'s offset was estimated by its fit, not held
    fixed (surpyval's saved form names the parameters fixed when
    fitting, ``"fixed"``)."""
    if not getattr(model, "offset", False):
        return False
    try:
        fixed = model.to_dict().get("fixed") or []
    except SAVE_ERRORS:
        return True
    return "gamma" not in fixed


#: The starts of surpyval's cautions about an offset fit's refits (its
#: ``bootstrap()``'s warnings: a ``UserWarning``, and a subclass of it for
#: the refits), which the draws say again in their own terms
#: (``_warn_refits``), pointing at the caller.
OFFSET_CAUTION = "The case bootstrap is inconsistent at an offset"
REFITS_CAUTION = "[0-9]+ of the [0-9]+ bootstrap refits (did not|failed)"
MODEL_CAUTION = "This model's likelihood has no finite maximum"

#: The start of its caution about the covariance of a fit that is not at a
#: maximum of its likelihood (``covariance()``'s),
#: which the draws say again too (``covariance_of``).
COVARIANCE_CAUTION = "This .*fit is not at a maximum"

#: What surpyval says of a fit with weights whose units are too few to tell
#: the spread of its parameters, or of some, from (from 0.37): in the error
#: of a distribution's ``covariance()``, and in the warning of a
#: regression's, whose covariance is then ``nan`` there.
WEIGHTS_CAUTION = "(?i).*with weights \\(w\\)"


class TooFewUnits(ValueError):
    """A fit with weights has too few units for its parameters' spread."""

    def __init__(self, label: str):
        super().__init__(
            f"{label}: it was fitted with weights (w), from which surpyval "
            "takes the spread of its parameters by how the units differ from "
            "each other, and too few units tell of them, or of one of them "
            "(one unit alone in its group, say). Fit it to more units, or "
            "without the weights where they are all the same, or give a list "
            "of models that says how far off it may be (refits to the same "
            "few units, resampled, would be too close together)."
        )


#: The share of the refits that may stop at an unverified maximum before
#: the draws say how many (as surpyval's bootstrap says them past it):
#: any with no finite maximum or left out are always said.
UNVERIFIED_SHARE = 0.02

#: Why an offset is held where it was fitted, and what to do instead
#: (``_fit_covariance``'s ``held``), where surpyval cannot resample.
CANNOT_RESAMPLE = (
    "surpyval cannot refit it to resampled data (its bootstrap() needs "
    "the data, which a model restored from a dict saved without them "
    "does not have)",
    "For the offset's uncertainty give a list of models (refits to "
    "resampled data, say).",
)


@contextmanager
def _kept_back(*cautions: str) -> Iterator[List[str]]:
    """Within it, surpyval's warnings that start as one of ``cautions``
    are kept from the caller, as they would point inside this package, and
    listed instead, to be said again. Any other warning passes as it is."""
    said: List[str] = []
    with warnings.catch_warnings():
        # The hook is process-wide state, as any catch_warnings is, and the
        # draws run on no threads.
        shown = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            if issubclass(category, UserWarning) and any(
                re.match(caution, str(message)) for caution in cautions
            ):
                said.append(str(message))
            else:
                shown(message, category, filename, lineno, file, line)

        warnings.showwarning = show
        for caution in cautions:
            warnings.filterwarnings(
                "always", message=caution, category=UserWarning
            )
        yield said


def covariance_of(
    fit,
    label: str,
    instead: str = "give its uncertainty another way: a list of models "
    "(refits to resampled data, say)",
):
    """``fit``'s parameter covariance (surpyval's ``covariance()``).

    Its caution about a fit that is not at a maximum of its likelihood
    (``COVARIANCE_CAUTION``) is said again as the draws' own, from the
    caller's line, with what to do ``instead``: not with an empty ``label``
    (``is_fit``, which only asks whether a model can be drawn), nor of an
    offset fit with no finite maximum, of which ``_warn_no_estimate`` says
    it. One with too few weighted units (``WEIGHTS_CAUTION``) has none, and
    raises ``TooFewUnits``, which says so."""
    maximum = getattr(fit, "maximum", None)
    try:
        with _kept_back(COVARIANCE_CAUTION, WEIGHTS_CAUTION) as said:
            covariance = fit.covariance()
    except ValueError as error:
        if re.match(WEIGHTS_CAUTION, str(error)):
            raise TooFewUnits(label) from error
        raise
    if any(re.match(WEIGHTS_CAUTION, caution) for caution in said):
        raise TooFewUnits(label)
    told = getattr(fit, "offset", False) and maximum == NO_FINITE_MAXIMUM
    if said and label and not told:
        warnings.warn(
            f"{label}: the fit is not at a maximum of the likelihood "
            f"(surpyval's maximum is {maximum!r}), so its covariance is the "
            "curvature where the search stopped, not the spread of the "
            "estimates, and a band from it is not their uncertainty. Fit "
            "the model again (to more data, or with a parameter fixed), or "
            f"{instead}.",
            stacklevel=outside_level(),
        )
    return covariance


def _bootstrap(model, label: str):
    """An offset fit's refits to resampled data (surpyval's
    ``bootstrap()``), and None; or none, and why the offset is then held
    (``_fit_covariance``'s ``held``): surpyval cannot resample its data,
    or every refit failed.

    surpyval's cautions about the refits (``OFFSET_CAUTION``,
    ``REFITS_CAUTION``, ``MODEL_CAUTION``) would point inside this
    package: they are kept from the caller and said again, from what the
    model and its refits record (``_warn_no_estimate``,
    ``_warn_refits``). Any other warning passes as it is."""
    try:
        with _kept_back(OFFSET_CAUTION, REFITS_CAUTION, MODEL_CAUTION):
            refits = model.bootstrap(
                BOOTSTRAP_REFITS, random_state=BOOTSTRAP_SEED
            )
    except (ValueError, *MODEL_ERRORS):
        return [], CANNOT_RESAMPLE
    models = list(refits.models)
    if not models:
        why = (
            f" ({refits.no_estimate} on resamples whose likelihood has no "
            "maximum at all: no failures, or fewer distinct failure times "
            "than parameters)"
            if refits.no_estimate
            else ""
        )
        return [], (
            f"every one of surpyval's {refits.n_boot} refits of it to "
            f"resampled data failed{why}",
            "For the offset's uncertainty fit it to more data, or give a "
            "list of models.",
        )
    _warn_refits(model, refits, label)
    return models, None


def _data(model) -> Optional[dict]:
    """The data ``model`` was fitted to, from surpyval's saved form of it
    with them; None where it does not have them."""
    try:
        return model.to_dict(with_data=True).get("data") or None
    except SAVE_ERRORS:
        return None


def _first_failure(model) -> Optional[float]:
    """The earliest time by which a unit of ``model``'s data is known to
    have failed (an exact failure, a left-censoring time or an interval's
    upper end; for a zero-inflated fit not its units dead on arrival, at
    0, nor a left-censoring time, which that share meets), past which no
    offset is possible on these data; None where no unit is known to have
    failed, or the model does not have its data."""
    data = _data(model)
    if data is None:
        return None
    x = np.asarray(data["x"], dtype=float)
    c = np.asarray(data["c"])
    upper = x[:, -1] if x.ndim == 2 else x
    failed = c != 1
    if getattr(model, "zi", False):
        failed &= ~((c == 0) & (upper == 0)) & (c != -1)
    return float(np.min(upper[failed])) if np.any(failed) else None


def _warn_refits(model, refits, label: str) -> None:
    """What an offset fit's draws from its refits (surpyval's
    ``ParametricBootstrap``) must be read with: where the offset was
    estimated, that a band from resampling at an estimated offset is not
    a consistent one, with how many refits put the offset past the data's
    first failure; and, where the refits are rough (any with no finite
    maximum or left out, or more than ``UNVERIFIED_SHARE`` at an
    unverified maximum), how many of each. Nothing with an empty ``label``
    (``_refits_fail``, which only asks whether any refit is there)."""
    if not label:
        return
    if _offset_estimated(model):
        first = _first_failure(model)
        past = (
            ""
            if first is None
            else (
                f" Here {sum(float(m.gamma) > first for m in refits.models)}"
                f" of the {len(refits.models)} refits put the offset past "
                f"the data's first failure ({first:.6g}), where no offset is "
                "possible for these data."
            )
        )
        warnings.warn(
            f"{label}: its model was fitted with an estimated offset, so "
            "its 'fit' draws are surpyval's refits of it to resampled data "
            "(bootstrap()), and a band from resampling at an estimated "
            "offset is not a consistent one (Bickel and Freedman, 1981, "
            "section 6): the offset's estimate behaves as the data's first "
            "failure, which a resample leaves out about a third of the "
            "time, so the band may cover less than its level, near the "
            "offset above all." + past + " Fix the offset when fitting "
            "(surpyval's fixed={'gamma': value}) for draws about it, or "
            "give a list of models.",
            stacklevel=outside_level(),
        )
    if not (
        refits.no_maximum
        or refits.failed
        or refits.unverified > UNVERIFIED_SHARE * refits.n_boot
    ):
        return
    parts = []
    if refits.no_maximum:
        parts.append(
            f"{refits.no_maximum} had no finite maximum of the likelihood "
            "(a parameter running off to its limit) and are drawn at the "
            "estimate they reached, where surpyval's bootstrap bounds "
            "count them at the limit they ran to"
        )
    if refits.failed:
        parts.append(f"{refits.failed} failed and are left out")
    if refits.unverified:
        parts.append(
            f"{refits.unverified} stopped at an unverified maximum and are "
            "kept"
        )
    warnings.warn(
        f"{label}: of the {refits.n_boot} refits of its model to resampled "
        "data that its 'fit' draws are picked from, "
        + "; ".join(parts)
        + ". The data barely determine the model: treat the band as "
        "rough.",
        stacklevel=outside_level(),
    )


def _covariance_draws(
    model,
    n: int,
    rng: np.random.Generator,
    label: str,
    held: Optional[Tuple[str, str]] = None,
) -> list:
    spec, varied, covariance, bounds = _fit_covariance(model, label, held)
    # A row of parameters a draw, those not varied as they were fitted.
    drawn = np.tile(np.asarray(spec.params, dtype=float), (n, 1))
    params = np.asarray(spec.params, dtype=float)[varied]
    scales = [_Scale(lower, upper) for lower, upper in bounds]
    # The delta method: the covariance on the unbounded scale.
    slopes = np.array([sc.slope(v) for sc, v in zip(scales, params)])
    centre = np.array([sc.forward(v) for sc, v in zip(scales, params)])
    scaled = covariance * np.outer(slopes, slopes)
    scaled = 0.5 * (scaled + scaled.T)
    values, vectors = np.linalg.eigh(scaled)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    z = centre + rng.standard_normal((n, len(varied))) @ root.T
    drawn[:, varied] = np.column_stack(
        [sc.inverse(z[:, j]) for j, sc in enumerate(scales)]
    )
    return [as_own(spec.build(row)) for row in drawn]


def fitted_object(model):
    """The fitted object whose parameters a node model's draws vary: a
    ``RegressionNode``'s regression model, a ``JointNode``'s joint model
    (two units of one joint fit share its draws), or the model itself."""
    from .joint_node import JointNode
    from .regression_node import RegressionNode

    if isinstance(model, (RegressionNode, JointNode)):
        return model.model
    return model


def shares_fit(a, b) -> bool:
    """Whether two node models are one fit: one object, or two
    ``RegressionNode`` of one regression model (at their own covariates),
    which share its draws."""
    return a is b or fitted_object(a) is fitted_object(b)


def carried(drawn: list, first, model) -> list:
    """The draws of ``first``'s model (``drawn``) for a node whose model,
    ``model``, shares its fit (``shares_fit``): the same draws, or, for a
    ``RegressionNode`` at other covariates, each drawn regression at its
    own covariates."""
    from .joint_node import JointNode
    from .regression_node import RegressionNode

    if model is first:
        return drawn
    if isinstance(model, JointNode):
        # Another unit of the same joint fit: its own prediction at each
        # draw's parameters.
        return [_unit_like(model, m.prediction.params) for m in drawn]
    if not isinstance(model, RegressionNode):
        return drawn
    return [
        RegressionNode(
            m.model, covariates=model.covariates, schedule=model.schedule
        )
        for m in drawn
    ]


def _kind(fit) -> str:
    """A surpyval model's kind, named for a message."""
    return type(fit).__name__


#: The largest share of a fit's draws surpyval may refuse (``with_params``)
#: before ``"fit"`` refuses: drawn on each parameter's scale, a draw
#: should never be refused, so more says the scales are wrong for it.
MOST_REFUSED = 0.02


class _Rebuilt:
    """A fitted model drawn through surpyval's ``with_params`` (see the
    module docstring): its parameters' ``names`` (``covariance_names``),
    their fitted values (``params``), their ``covariance``, each one's
    range (``bounds``, surpyval's ``parameter_bounds``; a mixture's
    weights (0, 1)), and the node model at other values (``rebuild``)
    or at a point of the scales the draws are made on (``unscaled``)."""

    def __init__(self, model, label: str):
        from .joint_node import JointNode, is_joint

        if isinstance(model, PosteriorPredictive):
            raise ValueError(
                f"{label}: its model is a Bayesian fit, drawn from its "
                "posterior, not rebuilt from its parameters."
            )
        self.model, self.label = model, label
        self.joint = is_joint(model)
        if self.joint:
            # The unit's prediction is what is rebuilt (surpyval's
            # DynamicPrediction.with_params), at the joint model's
            # parameters.
            fit = model.prediction if isinstance(model, JointNode) else model
        else:
            fit = fitted_object(model)
        self.fit = fit
        names = getattr(fit, "covariance_names", None)
        if callable(names):
            names = names()
        if not callable(getattr(fit, "with_params", None)) or names is None:
            raise ValueError(
                f"{label}: its model has no parameters to draw (it is not "
                "a surpyval parametric distribution or a surpyval model "
                "with a parameter covariance and with_params). Give a list "
                "of alternative models instead."
            )
        self.names = [str(name) for name in names]
        try:
            covariance = covariance_of(fit, label)
        except TooFewUnits:
            raise
        except (ValueError, *MODEL_ERRORS):
            covariance = None
        if covariance is None:
            way = _another_way(fit)
            why, instead = "built from parameters, say", "Give"
            if way is not None:
                why = f"it was fitted another way, {way!r}"
                instead = "Fit it by maximum likelihood (how='MLE'), or give"
            raise ValueError(
                f"{label}: 'fit' draws from the fitted model's parameter "
                "covariance (surpyval's covariance(), from a "
                f"maximum-likelihood fit), which this {_kind(fit)} does not "
                f"have ({why}). {instead} a list of models instead (refits "
                "to resampled data, say)."
            )
        covariance = np.atleast_2d(np.asarray(covariance, dtype=float))
        params = np.ravel(np.asarray(fit.params, dtype=float))
        if self.joint:
            covariance, params = _held_at_fit(covariance, params)
        # A mixture's last m parameters are its weights.
        self.m = len(np.ravel(fit.w)) if is_mixture(fit) else 0
        if self.m:
            params = np.r_[params, np.ravel(np.asarray(fit.w, dtype=float))]
        k = len(self.names)
        if len(params) != k:
            raise ValueError(
                f"{label}: its {_kind(fit)}'s parameters ({len(params)}) do "
                f"not line up with its covariance's ({self.names}). Give a "
                "list of models instead."
            )
        if covariance.shape == (k, k):
            covariance = self._held_at_ends(covariance, params)
        if covariance.shape != (k, k) or not np.all(np.isfinite(covariance)):
            untold = [
                name
                for name, row in zip(self.names, covariance)
                if not np.any(np.isfinite(row))
            ]
            which = f", with nothing of {', '.join(untold)}" if untold else ""
            raise ValueError(
                f"{label}: the fitted model's parameter covariance is not a "
                f"finite {k} x {k} matrix{which} (a covariate that the others "
                "determine, say, or a parameter on the edge of its range); "
                "fit the model without it, or give a list of models instead "
                "(refits to resampled data, say)."
            )
        self.params, self.covariance = params, covariance
        if _tried(self.rebuild, params) is None:
            raise ValueError(
                f"{label}: surpyval refuses to rebuild its fitted model at "
                "its own parameters; give a list of models instead."
            )
        self.bounds = self._bounds()

    def _held_at_ends(
        self, covariance: np.ndarray, params: np.ndarray
    ) -> np.ndarray:
        """``covariance`` with no variance for the parameters, but a
        mixture's weights, that the fit put on the edge of their range (the
        restoration factor of a repair that leaves a unit as new, say; within
        ``ON_THE_EDGE`` of it, as surpyval has it), whose row surpyval gives
        as ``nan``: every draw keeps them, which a warning says
        (``_warn_held``). Where it gives none of any other, nothing is held:
        the band would leave that one's spread out."""
        held = np.all(np.isnan(covariance), axis=1)
        edges = [
            [edge for edge in ends if edge is not None]
            for ends in self._ranges()
        ]
        if np.any(held[len(held) - self.m :]) or not all(  # noqa: E203
            any(abs(params[j] - edge) < ON_THE_EDGE for edge in edges[j])
            for j in np.flatnonzero(held)
        ):
            return covariance
        names = [name for name, at in zip(self.names, held) if at]
        _warn_held(names, list(params[held]), self.label)
        return _without(covariance, held)

    def rebuild(self, values):
        """The node model with the fit's parameters at ``values`` (in the
        order of ``names``; a mixture's last weight is the rest)."""
        values = np.asarray(values, dtype=float)
        if self.m:
            weights = values[-self.m :].copy()  # noqa: E203
            weights[-1] = 1.0 - weights[:-1].sum()
            drawn = self.fit.with_params(values[: -self.m], w=weights)
        else:
            drawn = self.fit.with_params(values)
        return self._node(drawn)

    def _node(self, drawn):
        from .joint_node import JointNode
        from .regression_node import RegressionNode

        if isinstance(self.model, JointNode):
            return _unit_like(self.model, drawn.params, prediction=drawn)
        if isinstance(self.model, RegressionNode):
            return RegressionNode(
                drawn,
                covariates=self.model.covariates,
                schedule=self.model.schedule,
            )
        return drawn

    def _ranges(self) -> list:
        """surpyval's range of each parameter (``parameter_bounds``)."""
        ranges = getattr(self.fit, "parameter_bounds", None)
        if ranges is None or len(ranges) != len(self.names):
            raise ValueError(
                f"{self.label}: surpyval gives no range for each of its "
                f"{_kind(self.fit)}'s parameters (parameter_bounds), which "
                "'fit' draws them within. Give a list of models instead "
                "(refits to resampled data, say)."
            )
        return list(ranges)

    def _bounds(self) -> list:
        """Each parameter's range, surpyval's (``parameter_bounds``, from
        0.29), but a renewal process's restoration factor in [0, 1] (as a
        diagram takes it, where surpyval allows a generalised renewal
        process's past 1). A parameter the fit holds fixed (no variance)
        is left as it is. A fitted value on or past an end of its range
        is refused: it has no normal approximation there."""
        ranges = self._ranges()
        variances = np.diag(self.covariance)
        k = len(self.params) - self.m
        out: list = []
        for j, (low, high) in enumerate(ranges):
            if j < k and variances[j] <= 0.0:
                out.append((None, None))
                continue
            if j == 0 and _restores(self.fit):
                high = 1.0 if high is None else min(float(high), 1.0)
            value = self.params[j]
            low = None if low is None else float(low)
            high = None if high is None else float(high)
            if _at_end(value, low, high):
                what = (
                    "a fitted weight"
                    if j >= k
                    else f"its fitted {self.names[j]}"
                )
                raise ValueError(
                    f"{self.label}: {what}, {float(value)!r}, is on or past "
                    f"the edge of its range ({low}, {high}), so it has no "
                    "normal approximation there; give a list of models "
                    "instead (refits to resampled data, say)."
                )
            out.append((low, high))
        return out

    def scaled(self) -> Tuple[np.ndarray, np.ndarray]:
        """The centre and covariance of the draws, on each parameter's
        scale (log for one bounded below by 0, logit for one in (0, 1),
        its own otherwise; a mixture's weights as their m - 1 log-ratios
        to the last, ``w_logits``), the covariance carried there by the
        delta method: ``G Sigma G^T``, ``G`` the scales' slopes."""
        k = len(self.params) - self.m
        scales = [_Scale(*b) for b in self.bounds[:k]]
        centre = [sc.forward(v) for sc, v in zip(scales, self.params)]
        rows = len(self.params) - (1 if self.m else 0)
        slopes = np.zeros((rows, len(self.params)))
        for j, (sc, v) in enumerate(zip(scales, self.params)):
            slopes[j, j] = sc.slope(v)
        if self.m:
            w = self.params[k:]
            centre += list(np.log(w[:-1] / w[-1]))
            for i in range(self.m - 1):
                slopes[k + i, k + i] = 1.0 / w[i]
                slopes[k + i, -1] = -1.0 / w[-1]
        return np.asarray(centre), slopes @ self.covariance @ slopes.T

    def unscaled(self, z):
        """The node model at a point ``z`` of the draws' scales."""
        k = len(self.params) - self.m
        values = np.array(
            [_Scale(*b).inverse(v) for b, v in zip(self.bounds[:k], z[:k])]
        )
        if not self.m:
            return self.rebuild(values)
        return self._node(self.fit.with_params(values, w_logits=z[k:]))


def _restores(fit) -> bool:
    """Whether ``fit`` is a surpyval renewal process, whose first
    parameter is its restoration factor: in [0, 1] as a diagram takes it
    (0 renews, 1 is minimal repair), where surpyval allows a generalised
    renewal process's past 1."""
    from ._processes import _is_renewal

    return _is_renewal(fit)


def _held_at_fit(
    covariance: np.ndarray, params: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """A joint model's covariance and parameters with the entries the fit
    did not estimate (their row of the covariance all ``nan``: an aliased
    coefficient, a spread held at 0 and its correlations, a correlation
    held at +-1, or a two-stage fit's marker part, whose bounds surpyval
    holds at its estimates too) given no variance, so that every draw
    keeps them; surpyval's ``with_params`` holds them at the fitted
    values whatever it is given, so a missing value is given as 0."""
    held = np.all(np.isnan(covariance), axis=1)
    params = np.where(held & ~np.isfinite(params), 0.0, params)
    return _without(covariance, held), params


def _without(covariance: np.ndarray, held) -> np.ndarray:
    """``covariance`` with no variance for the entries ``held``, which
    every draw then keeps."""
    covariance = covariance.copy()
    covariance[held, :] = 0.0
    covariance[:, held] = 0.0
    return covariance


def _unit_like(node, params, prediction=None):
    """A ``JointNode`` of ``node``'s unit (its covariates, readings and
    age, and the names of its readings) from the joint model at
    ``params``: ``prediction`` where it is that already."""
    if prediction is None:
        prediction = node.prediction.with_params(params)
    # (A copy: made anew, it would be checked, and warned of, at each draw.)
    out = copy.copy(node)
    out.prediction, out.model = prediction, prediction.model
    return out


def _redrawable(model, label: str) -> _Rebuilt:
    """``model`` as ``_Rebuilt``, or a ValueError, saying what to give
    instead, for a model whose parameters cannot be drawn."""
    return _Rebuilt(model, label)


def _tried(rebuild, values):
    """The model ``rebuild`` makes of ``values``, or None where surpyval
    refuses them (a value outside its parameter's range) or they are not
    finite."""
    if not np.all(np.isfinite(values)):
        return None
    try:
        return rebuild(values)
    except (ValueError, *MODEL_ERRORS):
        return None


def _rebuilt_draws(
    model, n: int, rng: np.random.Generator, label: str
) -> list:
    """``n`` draws of a model rebuilt by surpyval's ``with_params`` (see
    ``_Rebuilt``), from the normal approximation on each parameter's scale.
    A draw surpyval still refuses (a joint constraint, say) is drawn again
    (from ``rng`` itself, or, for a Sobol sequence's points, from a
    generator seeded by them) and counted, with a warning; more than
    ``MOST_REFUSED`` of them is refused."""
    rebuilt = _redrawable(model, label)
    if n == 0:
        return []
    centre, covariance = rebuilt.scaled()
    k = len(centre)
    values, vectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    z = centre + rng.standard_normal((n, k)) @ root.T
    out = [_tried(rebuilt.unscaled, row) for row in z]
    missing = [i for i, m in enumerate(out) if m is None]
    if not missing:
        return out
    if isinstance(rng, np.random.Generator):
        spare = rng
    else:
        import hashlib

        digest = hashlib.sha256(np.ascontiguousarray(z).tobytes()).digest()
        spare = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    refused = 0
    allowed = max(1, int(MOST_REFUSED * n))
    while missing:
        refused += len(missing)
        if refused > allowed:
            raise ValueError(
                f"{label}: surpyval refused {refused} of the {n} parameter "
                f"vectors drawn from its {_kind(rebuilt.fit)} fit's "
                f"covariance ({', '.join(rebuilt.names)}), drawn on each "
                "parameter's scale: more than "
                f"{MOST_REFUSED:.0%}, so the normal approximation of this "
                "fit is poor (its parameters are tied by a constraint, "
                "say). Give a list of models instead (refits to resampled "
                "data, say)."
            )
        again = centre + spare.standard_normal((len(missing), k)) @ root.T
        for i, row in zip(missing, again):
            out[i] = _tried(rebuilt.unscaled, row)
        missing = [i for i in missing if out[i] is None]
    warnings.warn(
        f"{label}: surpyval refused {refused} of the {n} parameter vectors "
        "drawn from its fit's covariance, and they were drawn again.",
        UserWarning,
        stacklevel=outside_level(),
    )
    return out


def is_fit(model) -> bool:
    """Whether ``"fit"`` can draw ``model``: a surpyval parametric fit with
    a finite parameter covariance, its parameters inside their ranges, an
    offset fit that surpyval can refit to resampled data (``_resampled``),
    a fitted model surpyval rebuilds by ``with_params`` (a regression, a
    degradation or repairable-unit process, a mixture), or a Bayesian fit
    (its posterior)."""
    if isinstance(model, PosteriorPredictive):
        return True
    try:
        _fit_draws(model, 0, np.random.default_rng(0), "")
    except (ValueError, TypeError, AttributeError):
        return False
    return True


def _refits_fail(model) -> bool:
    """Whether an offset fit with no covariance has no refit to resampled
    data to be drawn from either, every one of them failing (as of a fit
    to three failures). ``is_fit`` takes it for one that can be drawn, as
    only the refits tell; surpyval keeps them on the model, for its
    draws."""
    if not _resampled(model):
        return False
    try:
        _covariance_draws(model, 0, np.random.default_rng(0), "")
    except (ValueError, TypeError, AttributeError):
        return not _bootstrap(model, "")[0]
    return False


def left_out(
    models: Mapping[Hashable, Any], label: Callable[[tuple], str]
) -> Set[Hashable]:
    """The names of ``models`` whose model the uncertainty drawn when none
    is given leaves as it is, since ``"fit"`` cannot draw it (``is_fit``,
    ``_refits_fail``). Of those that surpyval fitted to data, by maximum
    likelihood or another way, a warning each, naming all
    that hold the fit (by their ``label``): a band without its uncertainty is
    too narrow."""
    holding: Dict[int, List[Hashable]] = {}
    for name, model in models.items():
        if not is_fit(model) or _refits_fail(model):
            holding.setdefault(id(fitted_object(model)), []).append(name)
    for names in holding.values():
        model = models[names[0]]
        if not _by_likelihood(model) and _another_way(model) is None:
            continue
        draws = (
            _covariance_draws if _is_distribution(model) else _rebuilt_draws
        )
        try:
            draws(model, 0, np.random.default_rng(0), label(tuple(names)))
        except (ValueError, TypeError, AttributeError) as error:
            warnings.warn(
                f"{error} Left as it was fitted, it makes the band drawn by "
                "default too narrow.",
                stacklevel=outside_level(),
            )
    return {name for names in holding.values() for name in names}


def fitted_together(
    models: Mapping,
    joined: Iterable[Iterable[Hashable]] = (),
    kind: str = "node",
) -> Dict[Hashable, str]:
    """The uncertainty drawn when none is given (#184): ``"fit"`` for each
    of ``models`` (by name) that is a surpyval fit with a parameter
    covariance, the names that share one fit (``shares_fit``), or are
    ``joined`` (a common-cause group's members, say), given together in a
    tuple, so that they share their draws; with a warning of each fit
    left out (``left_out``), ``kind`` what the names are of."""
    out = left_out(models, lambda names: input_label(kind, names))
    fitted = [name for name in models if name not in out]
    parent = {name: name for name in fitted}

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    holder: Dict[int, Hashable] = {}
    for name in fitted:
        # The nodes of one fit share its draws: one model object, or
        # regression nodes of one regression (at their own covariates).
        key = id(fitted_object(models[name]))
        parent[root(name)] = root(holder.setdefault(key, name))
    for names in joined:
        inside = [name for name in names if name in parent]
        for name in inside[1:]:
            parent[root(name)] = root(inside[0])
    together: Dict[Hashable, list] = {}
    for name in fitted:
        together.setdefault(root(name), []).append(name)
    return {
        names[0] if len(names) == 1 else tuple(names): FIT
        for names in together.values()
    }


def _quantiles(
    prior, n: int, rng: np.random.Generator, label: str, name
) -> np.ndarray:
    """``n`` draws from ``prior``, through its quantile function."""
    u = rng.random(n)
    if hasattr(prior, "qf"):
        values = prior.qf(u)
    elif hasattr(prior, "ppf"):
        values = prior.ppf(u)
    else:
        raise ValueError(
            f"{label}: the distribution for {name!r} needs a quantile "
            "function (qf, as surpyval's, or ppf, as scipy.stats')."
        )
    return np.asarray(values, dtype=float).reshape(-1)


def _closest(unknown: list, names: list) -> str:
    """ " Did you mean ...?" for the first of ``unknown`` close to one of
    ``names`` (#232), or ""."""
    for key in unknown:
        close = difflib.get_close_matches(str(key), [str(n) for n in names], 1)
        if close:
            return f" Did you mean {close[0]!r}?"
    return ""


def _model_name(model) -> str:
    """A model's kind for a message: its distribution's name."""
    if markov_spec(model) is not None:
        return "Markov component"
    return getattr(getattr(model, "dist", None), "name", "model")


def _parameter_draws(
    model, priors: Mapping, n: int, rng: np.random.Generator, label: str
) -> list:
    spec = _spec(model, label)
    names = spec.names
    unknown = [p for p in priors if p not in names]
    if unknown:
        raise ValueError(
            f"{label}: {sorted(map(str, unknown))} are not parameters of its "
            f"{_model_name(model)} model, whose parameters "
            f"are {names}.{_closest(unknown, names)}"
        )
    columns = np.tile(np.asarray(spec.params, dtype=float), (n, 1))
    for name, prior in priors.items():
        values = _quantiles(prior, n, rng, label, name)
        j = names.index(name)
        lower, upper = spec.bounds[j]
        outside = ~np.isfinite(values)
        if lower is not None:
            outside |= values <= lower
        if upper is not None:
            outside |= values >= upper
        if outside.any():
            raise ValueError(
                f"{label}: the distribution for {name!r} gives values "
                f"outside its range ({lower}, {upper}), in "
                f"{int(outside.sum())} of {n} draws. Give one that stays "
                "within it: a Beta for a probability, say."
            )
        columns[:, j] = values
    return [as_own(spec.build(row)) for row in columns]


def _ensemble_draws(
    models: Sequence,
    n: int,
    rng: np.random.Generator,
    label: str,
    needs: Sequence[str],
) -> list:
    if not models:
        raise ValueError(f"{label}: the list of models is empty.")
    for m in models:
        if not any(hasattr(m, name) for name in needs):
            raise ValueError(
                f"{label}: every alternative model needs "
                f"{' or '.join(needs)}, got {m!r}."
            )
    return [models[i] for i in rng.integers(len(models), size=n)]


def draw_models(
    model: Any,
    spec: Any,
    n: int,
    rng: np.random.Generator,
    label: str,
    needs: Sequence[str] = ("sf",),
) -> List[Any]:
    """``n`` plausible models of a node whose model is ``model``, as
    ``spec`` says (see the module docstring). ``needs``: the methods of
    which each of a list of models needs one, a life's survival function
    (a failure process's are its expected failures)."""
    if isinstance(spec, str):
        if spec != FIT:
            raise ValueError(
                f"{label}: unknown uncertainty {spec!r}; give 'fit', a dict "
                "of parameter distributions or a list of models."
            )
        if isinstance(model, PosteriorPredictive):
            # The posterior itself: one uniform a draw.
            return model._posterior_models(rng.random(n))
        return _fit_draws(model, n, rng, label)
    if isinstance(spec, Mapping):
        if not spec:
            raise ValueError(f"{label}: no parameter distributions given.")
        return _parameter_draws(model, spec, n, rng, label)
    if isinstance(spec, Sequence):
        return _ensemble_draws(spec, n, rng, label, needs)
    if hasattr(spec, "qf") or hasattr(spec, "ppf"):
        names = _spec(model, label).names
        raise ValueError(
            f"{label}: a distribution is given under the name of the "
            f"parameter it is of, {{{names[0]!r}: distribution}}: the "
            f"parameters of its {_model_name(model)} model are {names}."
        )
    raise ValueError(
        f"{label}: the uncertainty must be 'fit', a dict of parameter "
        f"distributions or a list of models, got {spec!r}."
    )


#: What a band over draws is, by the kinds of its uncertain inputs (see
#: ``band``).
CONFIDENCE, CREDIBLE, GIVEN, MIXED = "confidence", "credible", "given", "mixed"


def input_band(model: Any, spec: Any) -> str:
    """What drawing ``model`` as ``spec`` makes of its band: ``"credible"``
    for ``"fit"`` of a Bayesian fit (its posterior), ``"confidence"`` for
    ``"fit"`` of a fit with a parameter covariance or, for an offset fit,
    surpyval's refits to resampled data (its sampling uncertainty either
    way; at an estimated offset not a consistent band, which the draws
    warn), ``"given"`` for distributions or a list of models."""
    if isinstance(spec, str) and spec == FIT:
        return (
            CREDIBLE if isinstance(model, PosteriorPredictive) else CONFIDENCE
        )
    return GIVEN


def band(kinds: Iterable[str]) -> str:
    """What the band over draws of inputs of ``kinds`` (``input_band``'s)
    is: their one kind, or ``"mixed"``, a band over more than one kind of
    uncertainty at once (a confidence band's sampling uncertainty and a
    credible band's posterior, say)."""
    found = set(kinds)
    return found.pop() if len(found) == 1 else MIXED


def draw_ccf_models(
    group, spec: Any, n: int, rng: np.random.Generator
) -> List[Any]:
    """``n`` plausible common-cause models of a ``CCFGroup``, as ``spec``
    says: ``{parameter name: distribution}`` over its model's parameters
    (``beta``, an MGL model's ``gamma``, ``delta``, ..., an alpha-factor
    model's ``alpha_2``, ...; see ``ccf.parameters``), each drawn
    independently and in its range (``ccf.parameter_bounds``: ``[0, 1]``
    for all but a shock's rates), the others kept (alpha factors
    drawn to sum past 1 are refused, ``alpha_1`` being the remainder);
    or a list of models (``BetaFactor``, ``MGL`` or ``AlphaFactor``, for
    the group's size and with its model's basis), drawn with
    replacement."""
    from .ccf import _Model, parameter_bounds, parameters, with_parameters

    model = group.model
    label = f"Common-cause group {list(group.members)!r}"
    names = list(parameters(model))
    if isinstance(spec, Mapping):
        if not spec:
            raise ValueError(f"{label}: no parameter distributions given.")
        unknown = [p for p in spec if p not in names]
        if unknown:
            raise ValueError(
                f"{label}: {sorted(map(str, unknown))} are not parameters "
                f"of its model, {model!r}, whose parameters are {names}."
            )
        columns = {}
        for name, prior in spec.items():
            values = _quantiles(prior, n, rng, label, name)
            low, high = parameter_bounds(model, name)
            if not np.all((values >= low) & (values <= high)):
                raise ValueError(
                    f"{label}: the distribution for {name!r} gives values "
                    f"outside [{low:g}, {high:g}]."
                )
            columns[name] = values
        return [
            with_parameters(model, {k: v[i] for k, v in columns.items()})
            for i in range(n)
        ]
    if isinstance(spec, Sequence) and not isinstance(spec, str):
        if not spec:
            raise ValueError(f"{label}: the list of models is empty.")
        for m in spec:
            size = m.required_group_size() if isinstance(m, _Model) else None
            if (
                not isinstance(m, _Model)
                or size not in (None, len(group.members))
                or m.basis != model.basis
                or m.shocks != model.shocks
            ):
                raise ValueError(
                    f"{label}: every alternative model must be a "
                    "BetaFactor or an MGL or AlphaFactor model for "
                    f"{len(group.members)} "
                    f"members, splitting the {model.basis} as its model "
                    f"does, with {model.shocks} shocks; got {m!r}."
                )
        return [spec[i] for i in rng.integers(len(spec), size=n)]
    raise ValueError(
        f"{label}: its uncertainty must be a dict of distributions over its "
        f"model's parameters ({names}) or a list of models, got {spec!r}."
    )


def _variance(prior, label: str, name) -> float:
    """The variance of a parameter's distribution: its own (``var``), or
    from its quantile function on a fine grid of probabilities."""
    own = getattr(prior, "var", None)
    if callable(own):
        try:
            value = float(np.ravel(own())[0])
        except (TypeError, ValueError, AttributeError):
            value = float("nan")
        if np.isfinite(value) and value >= 0.0:
            return value
    u = (np.arange(4096) + 0.5) / 4096
    values = _quantiles_at(prior, u, label, name)
    return float(np.var(values))


def _quantiles_at(prior, u: np.ndarray, label: str, name) -> np.ndarray:
    if hasattr(prior, "qf"):
        values = prior.qf(u)
    elif hasattr(prior, "ppf"):
        values = prior.ppf(u)
    else:
        raise ValueError(
            f"{label}: the distribution for {name!r} needs a quantile "
            "function (qf, as surpyval's, or ppf, as scipy.stats')."
        )
    return np.asarray(values, dtype=float).reshape(-1)


def rebuilt_by_surpyval(model) -> bool:
    """Whether ``"fit"`` draws ``model`` through surpyval's
    ``with_params`` (a regression node, a degradation or repairable-unit
    process, a mixture: see the module docstring), not as a surpyval
    distribution's parameters."""
    if _is_distribution(model) or isinstance(model, PosteriorPredictive):
        return False
    try:
        _redrawable(model, "")
    except ValueError:
        return False
    return True


def model_values(model) -> Tuple[List[str], np.ndarray]:
    """The names and the values of a parametric node model's parameters, in
    the order ``varied_parameters`` gives their positions and
    ``moved_model`` takes them."""
    spec = (
        _redrawable(model, "")
        if rebuilt_by_surpyval(model)
        else parametric_spec(model) or markov_spec(model)
    )
    assert spec is not None  # a varied model is parametric
    return list(spec.names), np.asarray(spec.params, dtype=float)


def moved_model(model, values, label: str):
    """``model`` with its parameters (``model_values``'s) at ``values``,
    for the delta method's steps; a ValueError, saying what to do, where
    surpyval refuses them (a step past a parameter's range, which it does
    not give for these models)."""
    if not rebuilt_by_surpyval(model):
        spec = parametric_spec(model) or markov_spec(model)
        assert spec is not None  # a varied model is parametric
        return spec.build(list(values))
    built = _tried(
        _redrawable(model, label).rebuild, np.asarray(values, float)
    )
    if built is None:
        raise ValueError(
            f"{label}: a step of the delta method took a parameter of its "
            f"{_kind(fitted_object(model))} past its range, which surpyval "
            "refuses (and gives no range for, to step inside it): "
            "method='sobol' draws it from its fit instead."
        )
    return built


#: What draws a model whose parameters the delta method cannot move
#: (``require_levers``), on ``uncertainty_importance``.
DELTA_INSTEAD = "method='sobol' draws it from its fit."


def require_levers(
    model, spec, label: str, instead: str = DELTA_INSTEAD
) -> None:
    """Raise where a repairable diagram's delta method cannot vary a
    model's parameters: one ``"fit"`` draws through surpyval's
    ``with_params``, whose parameters are not levers of
    ``parameter_sensitivity``. ``instead``: what draws it on the route
    asked for."""
    if isinstance(spec, str) and spec == FIT and rebuilt_by_surpyval(model):
        raise ValueError(
            f"{label}: its model is a surpyval "
            f"{_kind(fitted_object(model))}, whose parameters are not "
            "levers of parameter_sensitivity, which the delta method "
            f"moves: {instead}"
        )


#: Why the delta method holds an estimated offset where it was fitted,
#: and what to do instead (``_fit_covariance``'s ``held``).
DELTA_HOLDS = (
    "the delta method moves the parameters a little about their "
    "estimates, weighed by that covariance",
    "method='sobol' draws the offset too, from surpyval's refits to "
    "resampled data.",
)

#: ``DELTA_HOLDS`` and ``DELTA_INSTEAD`` for ``expected_npv_uncertainty``'s
#: variance shares, whose draws take the offset, and every fit, already.
NPV_SHARES_HOLD = (
    "the variance shares (shares=True) are the delta method's, which "
    "moves the parameters a little about their estimates, weighed by "
    "that covariance",
    "The draws (samples) take the offset from surpyval's refits to "
    "resampled data; shares=False leaves the shares out.",
)
NPV_SHARES_INSTEAD = (
    "the draws (samples) take it from its fit, and shares=False leaves "
    "the variance shares out."
)


def varied_parameters(
    model, spec: Any, label: str, held: Tuple[str, str] = DELTA_HOLDS
):
    """For the delta method: the parameters a node's uncertainty
    varies, as their positions among the model's parameters, their values,
    their covariance (a fit's ``covariance()``, or the variances of the
    distributions given) and their bounds. A list of models has no
    parameters to vary. ``held``: why an estimated offset is held where
    it was fitted, and what to do instead (``DELTA_HOLDS``)."""
    if isinstance(spec, str):
        if spec != FIT:
            raise ValueError(
                f"{label}: unknown uncertainty {spec!r}; give 'fit', a dict "
                "of parameter distributions or a list of models."
            )
        if isinstance(model, PosteriorPredictive):
            raise ValueError(
                f"{label}: its model is a Bayesian fit. The delta method "
                "moves a model's parameters a little about one value and "
                "weighs the change by their covariance; a Bayesian fit has "
                "its posterior instead, which need not be near a normal "
                "about one value: method='sobol' draws from the posterior "
                "itself."
            )
        if rebuilt_by_surpyval(model):
            # Their ranges as surpyval gives them (parameter_bounds).
            rebuilt = _redrawable(model, label)
            return (
                list(range(len(rebuilt.params))),
                rebuilt.params,
                rebuilt.covariance,
                rebuilt.bounds,
            )
        if getattr(model, "offset", False):
            _warn_no_estimate(model, label)
        fitted, varied, covariance, bounds = _fit_covariance(
            model, label, held
        )
        params = np.asarray(fitted.params, dtype=float)[varied]
        return varied, params, covariance, bounds
    if isinstance(spec, Mapping):
        if not spec:
            raise ValueError(f"{label}: no parameter distributions given.")
        parameters = _spec(model, label)
        names = parameters.names
        unknown = [p for p in spec if p not in names]
        if unknown:
            raise ValueError(
                f"{label}: {sorted(map(str, unknown))} are not parameters of "
                f"its {_model_name(model)} model, whose "
                f"parameters are {names}."
            )
        params = np.asarray(parameters.params, dtype=float)
        bounds = parameters.bounds
        positions = [names.index(name) for name in spec]
        covariance = np.diag(
            [_variance(prior, label, name) for name, prior in spec.items()]
        )
        return (
            positions,
            params[positions],
            covariance,
            [bounds[j] for j in positions],
        )
    if isinstance(spec, Sequence):
        raise ValueError(
            f"{label}: a list of models has no parameters for the delta "
            "method to vary; method='sobol' draws from the list."
        )
    raise ValueError(
        f"{label}: the uncertainty must be 'fit', a dict of parameter "
        f"distributions or a list of models, got {spec!r}."
    )


def split_group_levers(key, spec, groups) -> Tuple[Optional[int], dict, Any]:
    """An uncertainty given under the tuple of a common-cause group's
    members (``groups``), with the group's own parameters named as its
    levers are (``ccf_beta``, ``ccf_alpha_2``, ..., as ``levers()`` and
    ``parameter_sensitivity`` key them): the group's index, its own
    parameters' distributions by their names (``beta``, ...), and what is
    left of ``spec`` for the members' one model. ``(None, {}, spec)`` for
    any other key or spec."""
    if not (isinstance(key, tuple) and isinstance(spec, Mapping)):
        return None, {}, spec
    index = next(
        (i for i, g in enumerate(groups) if set(g.members) == set(key)), None
    )
    if index is None:
        return None, {}, spec
    from .ccf import parameters

    own = {
        name[len("ccf_") :]: prior
        for name, prior in spec.items()
        if isinstance(name, str) and name.startswith("ccf_")
    }
    levers = [f"ccf_{name}" for name in parameters(groups[index].model)]
    unknown = [f"ccf_{name}" for name in own if f"ccf_{name}" not in levers]
    if unknown:
        raise ValueError(
            f"Common-cause group {list(key)!r}: {unknown} are not levers of "
            f"its model, {groups[index].model!r}, whose levers are "
            f"{levers}.{_closest(unknown, levers)}"
        )
    rest = {
        name: prior
        for name, prior in spec.items()
        if not (isinstance(name, str) and name.startswith("ccf_"))
    }
    return index, own, rest


def names_under(key, models: Mapping) -> tuple:
    """The names an uncertainty's ``key`` gives: a tuple's, unless the
    tuple is itself a name of ``models``, or the one name it is."""
    if isinstance(key, tuple) and key not in models:
        return key
    return (key,)


def without(
    uncertainty: Mapping, moved: Collection, models: Mapping
) -> Dict[Hashable, Any]:
    """An ``uncertainty`` of ``models`` but for those ``moved``: names drawn
    together with one of them are left together."""
    out: Dict[Hashable, Any] = {}
    for key, spec in uncertainty.items():
        left = tuple(n for n in names_under(key, models) if n not in moved)
        if left:
            out[left if len(left) > 1 else left[0]] = spec
    return out


def with_fits(
    uncertainty: Mapping, fits: Mapping, models: Mapping
) -> Dict[Hashable, Any]:
    """An ``uncertainty`` of ``models`` and, of their ``fits``, those of the
    names it does not give."""
    named = {n for key in uncertainty for n in names_under(key, models)}
    return {
        **uncertainty,
        **{
            key: spec
            for key, spec in fits.items()
            if named.isdisjoint(names_under(key, models))
        },
    }


def checked_sources(
    uncertainty: Mapping,
    models: Mapping[Hashable, Any],
    groups: Sequence,
    repeated: Optional[Mapping[Hashable, Hashable]] = None,
    kind: str = "node",
    known: str = "a component node",
) -> Tuple[List[Tuple[Any, tuple, Any]], Dict[int, Tuple[Any, Any]]]:
    """The uncertain inputs ``uncertainty`` gives, checked: for each name
    of ``models`` (or tuple of names) given, its key, its names and its
    uncertainty; and for each of the common-cause ``groups`` whose model
    is uncertain, by its index, its key and its uncertainty. The names
    given together have one model, a group's members are given together,
    and none is given twice. ``repeated`` are names that repeat another's
    place, whose uncertainty is that one's; ``kind`` and ``known`` are
    what a name is, for the messages."""
    from .non_repairable_rbd import NonRepairableRBD

    title = kind.capitalize()
    sources: List[Tuple[Any, tuple, Any]] = []
    seen: set = set()
    ccf_specs: Dict[int, Tuple[Any, Any]] = {}
    for key, spec in uncertainty.items():
        index = next((i for i, g in enumerate(groups) if key is g), None)
        if index is not None:
            if index in ccf_specs:
                raise ValueError(
                    f"Common-cause group {list(key.members)!r} is given "
                    "an uncertainty twice: under the CCFGroup and under "
                    "its members."
                )
            ccf_specs[index] = (key, spec)
            continue
        # A group's own parameters under its members' tuple, named as its
        # levers are (ccf_beta, ...), go to its model.
        index, own, spec = split_group_levers(key, spec, groups)
        if index is not None and own:
            if index in ccf_specs:
                raise ValueError(
                    f"Common-cause group {list(key)!r} is given an "
                    "uncertainty twice: under the CCFGroup and as "
                    f"{list(own)!r} under its members."
                )
            ccf_specs[index] = (groups[index], own)
            if not spec:
                continue
        members = names_under(key, models)
        for name in members:
            if repeated and name in repeated:
                raise ValueError(
                    f"{title} {name!r} is a repeat of {repeated[name]!r}"
                    f"; give the uncertainty of that {kind} instead."
                )
            if name not in models:
                raise ValueError(f"{name!r} in uncertainty is not {known}.")
            if name in seen:
                raise ValueError(
                    f"{title} {name!r} is given an uncertainty twice."
                )
            seen.add(name)
        if not members:
            raise ValueError(
                f"An empty tuple in uncertainty names no {kind}: give the "
                f"{kind}s that share the uncertainty."
            )
        model = models[members[0]]
        for name in members[1:]:
            theirs = models[name]
            if not (
                NonRepairableRBD._same_model(theirs, model)
                or shares_fit(theirs, model)
            ):
                raise ValueError(
                    f"{title}s {list(members)!r} share their uncertainty, "
                    "so they must have the same model (or regression "
                    "nodes of the same regression fit)."
                )
        sources.append((key, tuple(members), spec))
    # A common-cause group's members carry one model, so they share their
    # draws.
    for group in groups:
        holders = [
            members
            for _, members, _ in sources
            if set(members) & set(group.members)
        ]
        if holders and (
            len(holders) > 1 or not set(group.members) <= set(holders[0])
        ):
            raise ValueError(
                f"{title}s {list(group.members)!r} are a common-cause "
                "group, whose members carry one model: give their "
                f"uncertainty together, in one tuple of {kind}s (e.g. "
                f"{{{tuple(group.members)!r}: 'fit'}})."
            )
    return sources, ccf_specs


def input_label(kind: str, members: tuple) -> str:
    """An uncertain input named for a message, by its names and what
    ``kind`` of thing they name: ``Node 'a'``, or ``Nodes ['a', 'b']`` of
    names given together."""
    title = kind.capitalize()
    return (
        f"{title} {members[0]!r}"
        if len(members) == 1
        else f"{title}s {list(members)!r}"
    )


def half_named(label: str, others: list, what: str, together) -> None:
    """Warn that an input is drawn without ``others``, which hold the same
    fitted ``what`` and keep it as it is in every draw."""
    names = ", ".join(repr(n) for n in others)
    warnings.warn(
        f"{label} is drawn without {names}, which hold the same {what} "
        "object and keep it as fitted in every draw: if they are one "
        "population, its uncertainty is understated. Give them together, "
        f"{together!r}, to draw it once for all of them.",
        UserWarning,
        stacklevel=outside_level(),
    )


def warn_half_named(
    sources, models: Mapping[Hashable, Any], label: Callable[[tuple], str]
) -> None:
    """Warn of each of the ``sources`` (of ``checked_sources``) given
    without others of the ``models`` that hold the same fit (#214, see
    ``half_named``); ``label(names)`` names it."""
    named = {name for _, members, _ in sources for name in members}
    for _, members, _ in sources:
        others = [
            name
            for name, model in models.items()
            if name not in named and shares_fit(model, models[members[0]])
        ]
        if others:
            half_named(
                label(members),
                others,
                "model",
                {members + tuple(others): FIT},
            )


def require_drawable(
    sources, ccf_specs, models: Mapping[Hashable, Any], groups, kind: str
) -> None:
    """Raise where an input of ``checked_sources`` cannot be drawn, as
    drawing it would (an unknown parameter, a distribution without a
    quantile function, a model with no fit): each drawn no times."""
    rng = np.random.default_rng(0)
    for _, members, spec in sources:
        label = input_label(kind, members)
        draw_models(models[members[0]], spec, 0, rng, label)
    for i, (_, spec) in ccf_specs.items():
        draw_ccf_models(groups[i], spec, 0, rng)


def varied_ccf_parameters(group, spec: Any):
    """``varied_parameters`` for a common-cause group's model: the names
    of the parameters its uncertainty varies, their values, their
    covariance (the distributions' variances) and their bounds."""
    from .ccf import parameter_bounds, parameters

    model = group.model
    label = f"Common-cause group {list(group.members)!r}"
    names = list(parameters(model))
    if not isinstance(spec, Mapping):
        raise ValueError(
            f"{label}: a list of models has no parameters for the delta "
            "method to vary; method='sobol' draws from the list."
        )
    if not spec:
        raise ValueError(f"{label}: no parameter distributions given.")
    unknown = [p for p in spec if p not in names]
    if unknown:
        raise ValueError(
            f"{label}: {sorted(map(str, unknown))} are not parameters of its "
            f"model, {model!r}, whose parameters are {names}."
            f"{_closest(unknown, names)}"
        )
    values = parameters(model)
    chosen = list(spec)
    return (
        chosen,
        np.array([float(values[name]) for name in chosen]),
        np.diag(
            [_variance(prior, label, name) for name, prior in spec.items()]
        ),
        [parameter_bounds(model, name) for name in chosen],
    )
