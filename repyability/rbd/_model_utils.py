"""Helpers describing the *capabilities* of the reliability models the RBD
classes consume.

Historically the RBD code branched on ``model.dist.name`` string literals
(e.g. ``"FixedEventProbability"``, ``"Exponential"``) scattered across several
modules. That couples behaviour tightly to surpyval's internal naming: a
rename there silently changes results here. Centralising the checks in these
small helpers keeps that coupling in one place (easy to audit and to cover
with a compatibility test) and gives the call sites intention-revealing names.
"""

import math
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.utils.own_models import as_own

from .routes import Refused

if TYPE_CHECKING:
    from repyability.rbd.results import ModelParameters

#: What a model raises when it cannot work out what it is asked (a quantile,
#: a survival, a mean) at the values given: surpyval's models, and anything
#: else given as one, fail in these ways. Code that probes what a model can
#: do catches them, and lets anything else (a bug) through.
MODEL_ERRORS = (
    ArithmeticError,
    AttributeError,
    LookupError,
    NotImplementedError,
    RuntimeError,
    TypeError,
    ValueError,
)

#: What saving a model that cannot be saved raises (``serialise_model``,
#: a model's ``to_dict`` and ``json.dumps``).
SAVE_ERRORS = (AttributeError, NotImplementedError, TypeError, ValueError)

#: The cumulative hazard up to which a float tells a survival, ``exp(-H)``,
#: to all of its digits: past it they go one by one, and from some 745 the
#: survival is 0.
TOLD_TO = -math.log(np.finfo(float).tiny)


# surpyval distribution names whose event probability does not vary with time,
# i.e. ``sf(t)`` is constant. These behave as fixed per-demand probabilities
# rather than lifetime distributions.
FIXED_PROBABILITY_DIST_NAMES = frozenset(
    {"FixedEventProbability", "Bernoulli"}
)


#: Whether levers are being moved a little for a slope, and each model that
#: one has made then, with the model it was.
_NUDGING: ContextVar[bool] = ContextVar("nudging", default=False)
_WAS: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


@contextmanager
def nudging():
    """While a slope is taken: what a model with a lever moved was is kept,
    for ``before_nudge``."""
    token = _NUDGING.set(True)
    try:
        yield
    finally:
        _NUDGING.reset(token)


class NoSlope(Exception):
    """A value cannot follow so small a change of a model as a slope takes:
    it has no slope there (``_slopes`` gives it as nan)."""


def is_nudging() -> bool:
    """Whether a slope is being taken."""
    return _NUDGING.get()


def nudged(moved, model):
    """``moved``, which is the ``model`` with a lever moved."""
    if _NUDGING.get():
        as_own(moved)
        try:
            _WAS[moved] = model
        except TypeError:  # not weakly referenced
            pass
    return moved


def before_nudge(model):
    """What a grid that follows the ``model`` is sized by: the model itself,
    or what it was before a slope moved it a little. A slope is taken on one
    grid, or the grid's own error would move with it."""
    try:
        return _WAS.get(model, model)
    except TypeError:
        return model


def is_nudged(model) -> bool:
    """Whether a slope moved a lever of the ``model`` a little, or has just
    put it back."""
    return before_nudge(model) is not model


def is_mixture(model) -> bool:
    """Whether ``model`` is a surpyval ``MixtureModel``: its ``dist`` is
    only its components' distribution, and its parameters one row per
    component, so it is no single distribution of that name."""
    return type(model).__name__ == "MixtureModel"


def is_bayesian_fit(model) -> bool:
    """Whether ``model`` is a surpyval Bayesian fit (``fit_bayes``'s
    ``BayesianParametric``): its ``dist`` and ``params`` are only its
    posterior's family and medians, while its life is the posterior
    predictive, a mixture over the posterior (see
    ``PosteriorPredictive``)."""
    from surpyval.bayes import BayesianParametric

    return isinstance(model, BayesianParametric)


#: The functions a model taken as a life by what it can do (#93) has, each
#: taking times (or, ``qf``, probabilities) alone, and ``mean()``: a
#: diagram's exact methods integrate and differentiate the life through
#: them, and its simulations draw it through ``qf``.
LIFE_FUNCTIONS = ("sf", "ff", "df", "hf", "Hf", "qf", "mean")

#: What ``life_functions`` found for each model probed, while it lives.
_PROBED: "weakref.WeakKeyDictionary[Any, Dict[str, str]]" = (
    weakref.WeakKeyDictionary()
)


def life_functions(model) -> Dict[str, str]:
    """What ``model`` lacks of ``LIFE_FUNCTIONS``: each function it has
    not, or that fails with times alone, with why (surpyval's own message
    where it gives one). Empty when it has them all.

    Each is called once, at the median life (``qf(0.5)``; at 1 when the
    model has no quantile), and must give a number: a probability for
    ``sf`` and ``ff``, a mean that may be infinite (some units never
    failing). A regression's functions need covariates, so it lacks them
    all; a curve that ends at its data has no mean.
    """
    try:
        return dict(_PROBED[model])
    except (KeyError, TypeError):
        pass
    missing: Dict[str, str] = {}

    def call(name, *args):
        f = getattr(model, name, None)
        if not callable(f):
            missing[name] = "it has none"
            return None
        try:
            with np.errstate(all="ignore"):
                out = np.asarray(f(*args), dtype=float)
        except MODEL_ERRORS as error:
            missing[name] = f"{type(error).__name__}: {error}"
            return None
        if out.size != (args[0].size if args else 1) or np.isnan(out).any():
            missing[name] = f"it gave {out!r}, not a number"
            return None
        return out

    median = call("qf", np.array([0.5]))
    at = (
        median
        if median is not None and np.isfinite(median).all() and median > 0
        else np.array([1.0])
    )
    for name in ("sf", "ff", "df", "hf", "Hf"):
        out = call(name, at)
        if (
            out is not None
            and name in ("sf", "ff")
            and not 0.0 <= float(out[0]) <= 1.0
        ):
            missing[name] = f"it gave {float(out[0])!r}, not a probability"
    call("mean")
    try:
        _PROBED[model] = dict(missing)
    except TypeError:  # not weakly referenced
        pass
    return missing


def is_diagram_life(model) -> bool:
    """Whether ``model`` is a ``NonRepairableRBD`` taken as a life: one
    whose reliability changes with time."""
    from .non_repairable_rbd import NonRepairableRBD

    return isinstance(model, NonRepairableRBD) and not model.is_fixed


def is_markov_life(model) -> bool:
    """Whether ``model`` is a ``MarkovComponent`` with a lifetime (no
    way back from its failed states), taken as a life by its
    functions."""
    from .markov_node import MarkovComponent

    return isinstance(model, MarkovComponent) and not model.repairable


def is_repaired(model) -> bool:
    """Whether the ``model`` of a tree's event or a network's element is of
    one that is repaired (or tested): a component's spec, or a
    ``MarkovComponent`` with a way back from its failed states."""
    from .markov_node import MarkovComponent

    return isinstance(model, dict) or (
        isinstance(model, MarkovComponent) and model.repairable
    )


def by_functions(model) -> bool:
    """Whether ``model`` is a life taken by what it can do (#93): a
    surpyval model none of the kinds RePyability takes by its class (a
    parametric distribution, a mixture, a Bayesian fit, a degradation
    process, a non-parametric estimate, a joint model's), with every one
    of ``LIFE_FUNCTIONS`` (``life_functions``): a Royston-Parmar fit, a
    regression at one unit's covariates (``regression.at(Z)``), a
    destructive degradation model, and any other surpyval model with
    them. A ``NonRepairableRBD`` whose reliability changes with time is
    one too: a subassembly replaced whole at its failure, taken by its
    functions (its ``qf`` inverting its ``ff``); and so are a life with a
    demand mode beside it (``_demands.LifeWithDemands``) and a delay and
    then a repair (``_repair_delay.DelayedRepair``)."""
    from surpyval import NonParametric, Parametric

    from ._degradation import is_degradation
    from ._demands import LifeWithDemands
    from ._repair_delay import DelayedRepair
    from .joint_node import is_joint

    if (
        is_diagram_life(model)
        or is_markov_life(model)
        or isinstance(model, (LifeWithDemands, DelayedRepair))
    ):
        return True
    if not type(model).__module__.startswith("surpyval."):
        return False
    if (
        isinstance(model, (Parametric, NonParametric))
        or is_mixture(model)
        or is_bayesian_fit(model)
        or is_degradation(model)
        or is_joint(model)
    ):
        return False
    return not life_functions(model)


def distribution_name(model) -> Optional[str]:
    """Return the surpyval distribution name of ``model``.

    Returns ``None`` for models that do not expose a surpyval distribution
    (e.g. a ``StandbyModel``, ``RepeatedNode``, nested RBD, or the perfect
    reliability/unreliability helpers), and for a ``MixtureModel``, whose
    ``dist`` is only its components': a mixture of exponentials is not
    memoryless, nor is it rebuilt by ``from_params``; and for a surpyval
    Bayesian fit, whose life is a mixture over its posterior.
    """
    dist = getattr(model, "dist", None)
    if dist is None or is_mixture(model) or is_bayesian_fit(model):
        return None
    return getattr(dist, "name", None)


def is_fixed_probability(model) -> bool:
    """True if ``model`` is a time-invariant (fixed) event probability."""
    return distribution_name(model) in FIXED_PROBABILITY_DIST_NAMES


#: The values of a surpyval parametric model's offset (``gamma``),
#: limited-failure-population (``lfp_p``), zero-inflation (``f0``) and
#: hazard-ratio (``hr``) options that mean it has none of them (its
#: ``extras`` hold those it has).
_NONE = {"gamma": 0.0, "lfp_p": 1.0, "f0": 0.0, "hr": 1.0}
#: The options that make a model's life more than its distribution's
#: parameters can state (a hazard ratio folds into some: see
#: ``life_parameters``).
_SHAPING = ("gamma", "lfp_p", "f0")


def has_none_of(model, options) -> bool:
    """Whether a surpyval parametric model has none of ``options`` (of
    ``_NONE``): the one statement of what a plain model is. A model with
    no ``extras`` has none."""
    extras = getattr(model, "extras", None)
    if not isinstance(extras, dict):
        extras = {}
    return all(
        extras.get(name, _NONE[name]) == _NONE[name] for name in options
    )


def lfp_p(model) -> Optional[float]:
    """The share of a surpyval limited-failure-population model's units
    that ever fail (1 for any other surpyval model); None for a model
    without one (not surpyval's)."""
    return getattr(model, "lfp_p", None)


def has_density(model) -> bool:
    """Whether a time has a density: one that is always the same length
    (``ExactEventTime``), say, has none."""
    try:
        model.df(np.ones(1))
    except MODEL_ERRORS:
        return False
    return True


def never_fails(model) -> float:
    """The fraction of units that never fail: ``1 - lfp_p`` for a surpyval
    limited-failure-population model, to the power of its hazard ratio;
    those that do not fail at once, for a probability of failing;
    for a life made of others (a standby arrangement, a degrading part),
    some of which may never end, the probability that it never fails; for
    a Bayesian fit's posterior predictive, or a model taken by its
    functions (see ``life_functions``), the share its survival function
    levels off at;
    0 for any other."""
    if distribution_name(model) is None:
        own = getattr(model, "never_fails", None)
        if isinstance(own, float):
            return own
        if by_functions(model):
            with np.errstate(all="ignore"):
                floor = float(np.ravel(model.sf(np.array([np.inf])))[0])
            return floor if 0.0 < floor <= 1.0 else 0.0
        survival = getattr(model, "_sf_model", None)
        return float(getattr(survival, "never_fails", 0.0) or 0.0)
    if is_fixed_probability(model):
        return float(np.ravel(model.sf(np.ones(1)))[0])
    p = lfp_p(model)
    if p is None:
        return 0.0
    return max(0.0, 1.0 - float(p)) ** hazard_ratio(model)


def always_works(model) -> bool:
    """Whether ``model`` never fails at all: ``PerfectReliability``, or a
    fixed probability of failing of 0 (as a ``node_availability`` of 1
    gives). A node with such a model is a junction."""
    from .helper_classes import PerfectReliability

    if model is PerfectReliability or isinstance(model, PerfectReliability):
        return True
    if is_fixed_probability(model):
        try:
            return float(np.ravel(model.ff(1.0))[0]) == 0.0
        except MODEL_ERRORS:
            return False
    return False


def is_exponential(model) -> bool:
    """True if ``model`` is a plain surpyval Exponential lifetime: no
    offset, every unit fails and none is dead on arrival. Only then is it
    memoryless from time 0 with rate ``1 / mean``."""
    return distribution_name(model) == "Exponential" and has_none_of(
        model, _SHAPING
    )


def hazard_ratio(model) -> float:
    """A surpyval parametric model's hazard ratio (its ``hr``: its
    hazard that many times its distribution's, its survival ``R(t) **
    hr``), 1 for a model without one."""
    extras = getattr(model, "extras", None)
    if not isinstance(extras, dict):
        return _NONE["hr"]
    return float(extras.get("hr", _NONE["hr"]))


def life_parameters(model) -> Optional[Tuple[str, Tuple[float, ...]]]:
    """``(name, params)``: a plain surpyval parametric life's distribution
    and its parameters as a life (no offset, limited failure population or
    zero inflation), or None. A hazard ratio is folded in where it is a
    parameter: an Exponential's rate times it, a Weibull's scale times
    its ``-1 / beta``-th power; a model of any other distribution with
    one is None. The one place a closed form reads a life's rate or
    scale."""
    from surpyval import Parametric

    name = distribution_name(model)
    if (
        name is None
        or not isinstance(model, Parametric)
        or not has_none_of(model, _SHAPING)
    ):
        return None
    params = tuple(float(p) for p in np.atleast_1d(model.params))
    if len(params) != getattr(model.dist, "k", len(params)):
        return None  # a regression's, its coefficients with them
    ratio = hazard_ratio(model)
    if ratio == 1.0:
        return name, params
    if name == "Exponential":
        return name, (params[0] * ratio,)
    if name == "Weibull":
        alpha, beta = params
        return name, (alpha * ratio ** (-1.0 / beta), beta)
    return None


def model_mean(model) -> float:
    """The model's mean lifetime as a plain float: infinite for a
    limited-failure-population model, some of whose units never fail, or a
    probability of failing (whose own ``mean`` is the probability)."""
    if is_fixed_probability(model):
        return math.inf if never_fails(model) > 0.0 else 0.0
    return float(np.ravel(model.mean())[0])


def model_ff(model, x, *args, **kwargs) -> Any:
    """A model's probability of failing by ``x``: its own ``ff``, which
    keeps a small one's precision where one less its reliability would
    not; that, for a model without one."""
    if hasattr(model, "ff"):
        return model.ff(x, *args, **kwargs)
    return 1.0 - np.asarray(model.sf(x, *args, **kwargs))


def _at(function, x, *args, **kwargs) -> np.ndarray:
    """A life's ``function`` at the ages ``x``, as floats in their shape."""
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        out = np.asarray(function(x.ravel(), *args, **kwargs), dtype=float)
    return np.broadcast_to(out.ravel(), x.size).reshape(x.shape)


def own_hazard(model) -> Optional[Callable]:
    """The cumulative hazard function of a life that has one of its own:
    surpyval's, a regression block's (its fitted model's), and what is made
    of them. It goes on past the age by which the life's survival rounds to
    0. None for a life that is known by its survival function alone (a
    diagram, a Markov chain, a standby arrangement, ...)."""
    if is_diagram_life(model) or is_markov_life(model):
        return None
    return getattr(model, "_Hf_at", getattr(model, "Hf", None))


def model_hazard(model, x, *args, **kwargs) -> np.ndarray:
    """The cumulative hazard of a life at the ages ``x``, as floats in their
    shape: its own (``own_hazard``), or minus the log of its survival.
    ``args`` and ``kwargs`` are its functions'."""
    hazard = own_hazard(model)
    if hazard is not None:
        return _at(hazard, x, *args, **kwargs)
    with np.errstate(divide="ignore"):
        return -np.log(np.clip(_at(model.sf, x, *args, **kwargs), 0.0, 1.0))


def dead_apart(model) -> Tuple[Any, float]:
    """A model of a model's units that are not dead on arrival, and the
    share that is: the model itself, and 0, where it has none, or the two
    cannot be told apart (a Bayesian fit has a share for each draw)."""
    if distribution_name(model) is None or has_none_of(model, ("f0",)):
        return model, 0.0
    dead, ever, given = float(model.f0), float(model.lfp_p), {}
    if ever < 1.0:
        given["lfp_p"] = (ever - dead) / (1.0 - dead)
    live = model.with_params(model.params, f0=0.0, **given)
    ratio = hazard_ratio(model)
    # (A hazard ratio is of the share that is dead too. Those of a life that
    # would end before 0 are not in it: they are among ``live``'s.)
    return live, dead if ratio == 1.0 else 1.0 - (1.0 - dead) ** ratio


def from_age(
    model, age, later, *args, new: Any = False, **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    """The chances that a unit of the life ``model`` that works at ``age``
    still works at the age ``later``, and that it has failed by then
    (arrays that broadcast together), each worked out as itself.

    They are ``exp(-(H(later) - H(age)))`` and one less it, from the life's
    cumulative hazard, which tells at any age, however few units get to it
    (the survival there does not: ``TOLD_TO``). While no more than half of
    all units have failed by ``later``, the second is ``(F(later) - F(age))
    / (1 - F(age))``, so that a small one keeps its digits. A unit past the
    end of every life fails at once: 0 and 1. One that is ``new`` at its age
    may be dead on arrival: its are ``1 - F`` and ``F``. Of any other it is
    known that it was not, and ``F`` is that of those that are not: beside a
    share that is dead, what few fail later would lose their digits. Beside
    a share that never fails they would too: those that do are taken by
    themselves, with the chance that a unit still working is one of them."""
    live, dead = dead_apart(model)
    if dead and not np.any(new):
        model = live
    elif dead and not np.all(new):
        if_new, if_not = (
            from_age(model, age, later, *args, new=each, **kwargs)
            for each in (True, False)
        )
        works, fails = (np.where(new, a, b) for a, b in zip(if_new, if_not))
        return works, fails
    never = 0.0 if distribution_name(model) is None else never_fails(model)
    if (
        0.0 < never < 1.0
        and not is_fixed_probability(model)
        and has_none_of(model, ("f0", "hr"))
    ):
        some = model.with_params(model.params, lfp_p=1.0)
        works, fails = from_age(some, age, later, new=new)
        left = np.exp(-model_hazard(some, np.where(new, 0.0, age)))
        left = (1.0 - never) * np.where(new, 1.0, left)
        works, fails = never + left * works, left * fails
        return works / (never + left), fails / (never + left)
    age, later = np.asarray(age, dtype=float), np.asarray(later, dtype=float)
    # (Both at once: a life may take long to work out.)
    x = np.concatenate([age.ravel(), later.ravel()])

    def split(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        first, second = values[: age.size], values[age.size :]
        first = np.where(new, 0.0, first.reshape(age.shape))
        return first, second.reshape(later.shape)

    gone, gone_by = split(_at(partial(model_ff, model), x, *args, **kwargs))
    spent, spent_by = split(model_hazard(model, x, *args, **kwargs))
    with np.errstate(all="ignore"):
        works = np.minimum(np.exp(spent - spent_by), 1.0)
        fails = np.where(
            gone_by <= 0.5,
            np.maximum(gone_by - gone, 0.0) / (1.0 - gone),
            -np.expm1(np.minimum(spent - spent_by, 0.0)),
        )
    ended = np.isposinf(spent)
    return np.where(ended, 0.0, works), np.where(ended, 1.0, fails)


def reached(survival) -> bool:
    """Whether any of a life's units get to an age that they have the chance
    ``survival`` of getting to, as far as a float can tell (``TOLD_TO``):
    below the smallest that it holds in full the digits go one by one, and
    with them what is worked out over that chance."""
    return bool(np.ravel(survival)[0] >= np.finfo(float).tiny)


def require_told(model, first: float, age: float, who: str) -> None:
    """Refuse to take a unit of the life ``model`` (``who`` names it) from
    the age ``first`` to ``age`` working, if what is left of it there cannot
    be told: where the life is known by its survival alone (``own_hazard``),
    and next to no unit gets through to there (``TOLD_TO``)."""
    if own_hazard(model) is not None:
        return
    before, by = model_hazard(model, [first, age])
    if before <= TOLD_TO < by:
        raise ValueError(
            f"{who} is taken to work at the age {age:g}, which next to no "
            "unit of its life gets to (its reliability there is under "
            "1e-307): what is left there of a life worked out from others "
            f"(a {type(model).__name__}) cannot be told. Check that its life "
            "and the times are in one unit, or draw what its life is made of "
            "as components of the diagram."
        )


def failure_time_scale(model) -> float:
    """A typical failure time of ``model``, to size grids and searches by.

    Its mean lifetime; or, when some of its units never fail (so that mean
    is infinite), the mean lifetime of the units that do fail: the same
    distribution with its offset and hazard ratio but without ``p`` and
    ``f0``, or, of any other model, their median. NaN when none is finite.
    """
    from ._from_zero import from_zero

    mean = model_mean(model)
    if np.isfinite(mean):
        return mean
    if distribution_name(model) is not None and never_fails(model) > 0.0:
        kept = {k: v for k, v in model.extras.items() if k in ("gamma", "hr")}
        failing = model.dist.from_params(list(np.ravel(model.params)), **kept)
        mean = model_mean(from_zero(failing))
        if np.isfinite(mean):
            return mean
    share = never_fails(model)
    if 0.0 < share < 1.0:
        # The median life of the units that fail.
        failed = 0.5 * (1.0 - share)
        try:
            with np.errstate(all="ignore"):
                if callable(getattr(model, "qf", None)):
                    median = float(np.ravel(model.qf(failed))[0])
                else:
                    from ._measures import quantiles

                    median = float(quantiles(model.sf, model.ff, failed))
        except MODEL_ERRORS:
            median = float("nan")
        if np.isfinite(median) and median > 0.0:
            return median
    return float("nan")


#: The shares a model may have after its distribution's parameters, in the
#: order of surpyval's ``covariance()`` (a limited failure population's
#: ``lfp_p``, then a zero-inflated one's ``f0``), each with the flag that
#: says a fit estimated it and the value that means it has none.
_SHARES = (("lfp", "lfp_p", 1.0), ("zi", "f0", 0.0))


class ParametricSpec(NamedTuple):
    """A parametric model's parameters (see ``parametric_spec``)."""

    cls: Any
    params: List[float]
    names: List[str]
    extras: Dict[str, Any]
    bounds: List[tuple]

    def build(self, values) -> Any:
        """The model with its parameters at ``values``, in the order of
        ``params``."""
        shares = {share for _, share, _ in _SHARES}
        own = [float(v) for n, v in zip(self.names, values) if n not in shares]
        given = {
            n: float(v) for n, v in zip(self.names, values) if n in shares
        }
        return self.cls.from_params(own, **{**self.extras, **given})

    @property
    def has_shares(self) -> bool:
        """Whether some of the units are dead on arrival or never fail
        (and no hazard ratio is on the whole of it, which would no longer
        be a sum over the shares; see ``without_shares``)."""
        return self.extras.get("hr", 1.0) == 1.0 and any(
            share in self.names for _, share, _ in _SHARES
        )

    def without_shares(self) -> Tuple[Any, float, float]:
        """The life of the units that are neither dead on arrival nor never
        fail, and the shares ``p`` that ever fail and ``f0`` dead on
        arrival: the model's ``F(t)`` is ``f0 (1 - F0(t)) + p F0(t)``, with
        ``F0`` that life's."""
        shares = {share: none for _, share, none in _SHARES}
        life = self.cls.from_params(
            [v for n, v in zip(self.names, self.params) if n not in shares],
            **{k: v for k, v in self.extras.items() if k not in shares},
        )
        p, f0 = (float(self.extras.get(k, none)) for k, none in shares.items())
        return life, p, f0


def parametric_spec(model) -> Optional[ParametricSpec]:
    """The parameters of a parametric node model, or ``None`` when it has no
    reconstructable distribution parameters (a ``StandbyModel``,
    ``RepeatedNode``, nested RBD, a repeated node's source name, the
    perfect-reliability helpers, or a fitted non-parametric model).

    ``params`` and ``names`` are its distribution's, then the share that
    ever fails (``lfp_p``, a limited failure population) and the share dead
    on arrival (``f0``, zero inflation) where it has them: the order of
    surpyval's ``covariance()``. ``extras`` are surpyval's ``model.extras``
    (the offset kept as it is), ``bounds`` each parameter's range as its
    distribution bounds it (None where it does not), and ``build(values)``
    the model with its parameters at ``values``.

    Used by parameter sensitivity and uncertainty to rebuild a model with
    moved or drawn parameters. It is faithful for exactly the models
    ``serialisation`` round-trips (surpyval parametric distributions), since
    it goes through the same ``dist name`` + ``from_params`` reconstruction.
    """
    import surpyval

    name = distribution_name(model)
    if name is None:
        return None
    cls = getattr(surpyval, name, None)
    if cls is None or not hasattr(cls, "from_params"):
        return None
    params = [float(p) for p in np.atleast_1d(model.params)]
    if len(params) != getattr(cls, "k", len(params)):
        # Not the distribution's own parameters: a regression's (its
        # baseline's and its coefficients), which from_params does not
        # take.
        return None
    dist = getattr(model, "dist", None)
    names = getattr(dist, "parameter_names", None)
    if not names or len(list(names)) != len(params):
        names = [f"param{i}" for i in range(len(params))]
    names = list(names)
    bounds = list(getattr(cls, "bounds", None) or [])
    if len(bounds) != len(params):
        bounds = [(None, None)] * len(params)
    extras = dict(getattr(model, "extras", {}))
    for flag, share, none in _SHARES:
        value = extras.get(share, none)
        if getattr(model, flag, False) or value != none:
            params.append(float(value))
            names.append(share)
            bounds.append((0, 1))
    return ParametricSpec(cls, params, names, extras, bounds)


def model_parameters(model) -> Optional["ModelParameters"]:
    """A parametric model's parameters, to rebuild the model with them
    moved or drawn (for a sensitivity or an uncertainty of your own).

    Parameters
    ----------
    model : object
        A node's life or repair model: a surpyval parametric fit, or
        anything else a diagram takes.

    Returns
    -------
    ModelParameters or None
        The parameters, their names and ranges, and ``build(values)``,
        which rebuilds the model (see
        [`ModelParameters`][repyability.ModelParameters]). ``None`` where
        the model has none to rebuild: a nested diagram, a standby or
        load-sharing group, a repeated node, a mixture, a Bayesian or
        non-parametric fit, ``PerfectReliability``, a name or ``None``.

    Examples
    --------
    A limited failure population: its share that ever fails is a
    parameter too.

    >>> import surpyval as surv
    >>> from repyability import model_parameters
    >>> model = surv.Weibull.from_params([100.0, 2.0], lfp_p=0.3)
    >>> found = model_parameters(model)
    >>> found.names
    ['alpha', 'beta', 'lfp_p']
    >>> rebuilt = found.build([100.0, 2.0, 0.6])
    >>> round(float(rebuilt.ff(1e4)), 4)
    0.6
    >>> model_parameters("a name") is None
    True
    """
    from repyability.rbd.results import ModelParameters

    if model is None or isinstance(model, str):
        return None
    spec = parametric_spec(model)
    if spec is None:
        return None
    return ModelParameters(
        spec.cls,
        list(spec.params),
        list(spec.names),
        dict(spec.extras),
        list(spec.bounds),
    )


class CovariateSpec(NamedTuple):
    """A ``RegressionNode``'s covariates as levers, with the
    interface of a ``ParametricSpec``: ``params`` the covariates, ``names``
    ``"covariate.<name>"`` (the model's feature names, or their places),
    ``bounds`` none, and ``build(values)`` the node at those covariates."""

    node: Any
    params: List[float]
    names: List[str]
    bounds: List[tuple]

    def build(self, values) -> Any:
        """The node at the covariates ``values``."""
        from repyability.rbd.regression_node import RegressionNode

        covariates = [float(v) for v in values]
        return RegressionNode(self.node.model, covariates=covariates)


def covariate_spec(model) -> Optional[CovariateSpec]:
    """The covariates of a ``RegressionNode`` at fixed covariates, as
    levers, or None for any other model (one along a schedule has no one
    value to move)."""
    from repyability.rbd.regression_node import RegressionNode

    if not isinstance(model, RegressionNode) or model.covariates is None:
        return None
    params = [float(z) for z in model.covariates]
    features = getattr(model.model, "feature_names", None)
    if not features or len(list(features)) != len(params):
        features = [str(i) for i in range(len(params))]
    names = [f"covariate.{name}" for name in features]
    return CovariateSpec(model, params, names, [(None, None)] * len(params))


class UsageSpec(NamedTuple):
    """A life at a usage rate's rate as a lever (surpyval's
    ``EquivalenceModel.at_usage(rate)``), with the interface of a
    ``ParametricSpec``: ``params`` the rate, ``names`` ``"rate"``,
    ``bounds`` 0 and up, and ``build(values)`` the model's life at that
    rate."""

    life: Any
    params: List[float]
    names: List[str]
    bounds: List[tuple]

    def build(self, values) -> Any:
        """The model's life at the rate ``values[0]``."""
        return self.life.model.at_usage(float(values[0]))


def usage_spec(model) -> Optional[UsageSpec]:
    """The rate of a life at a usage rate, as a lever, or None for any
    other model."""
    from ._usage import is_life_at_usage

    if not is_life_at_usage(model):
        return None
    return UsageSpec(model, [float(model.rate)], ["rate"], [(0, None)])


class MarkovSpec(NamedTuple):
    """A Markov component's rates as levers (``MarkovComponent``), with
    the interface of a ``ParametricSpec``: ``params`` its transitions'
    rates, ``names`` ``"rate:<from>-><to>"`` for each, ``bounds`` 0
    and up, and ``build(values)`` the component with them at
    ``values``."""

    component: Any
    params: List[float]
    names: List[str]
    bounds: List[tuple]
    #: No surpyval distribution's (see ``ParametricSpec``).
    cls: Any = None
    extras: Any = {}

    def build(self, values) -> Any:
        """The component with its rates at ``values``."""
        return self.component.with_rates(
            {
                move: float(value)
                for move, value in zip(self.component.rates, values)
            }
        )


def markov_spec(model) -> Optional[MarkovSpec]:
    """The rates of a Markov component, as levers, or None for any
    other model."""
    from .markov_node import MarkovComponent

    if not isinstance(model, MarkovComponent):
        return None
    return MarkovSpec(
        model,
        [float(rate) for rate in model.rates.values()],
        model.rate_names(),
        [(0, None)] * len(model.rates),
    )


def lever_spec(model):
    """What parameter sensitivity moves in a node's model: its
    parameters (``parametric_spec``), a regression node's covariates
    (``covariate_spec``), a life at a usage rate's rate
    (``usage_spec``), or a Markov component's rates (``markov_spec``);
    None for a model with none."""
    return (
        parametric_spec(model)
        or covariate_spec(model)
        or usage_spec(model)
        or markov_spec(model)
    )


def nonparametric(model) -> bool:
    """Whether a node's model is, or is built from, a surpyval
    non-parametric fit (a nested RBD refuses one when it is built)."""
    from surpyval import NonParametric

    from repyability.non_repairable import NonRepairable
    from repyability.rbd.degrading_node import DegradingNode
    from repyability.rbd.repeated_node import RepeatedNode
    from repyability.rbd.repeated_standby_node import RepeatedStandbyNode
    from repyability.rbd.standby_node import StandbyModel

    if isinstance(model, NonParametric):
        return True
    if isinstance(model, StandbyModel):
        return any(nonparametric(unit) for unit in model.reliabilities)
    if isinstance(model, (RepeatedNode, RepeatedStandbyNode)):
        return nonparametric(model.model)
    if isinstance(model, DegradingNode):
        return any(nonparametric(stage) for _, stage in model.stages)
    if isinstance(model, NonRepairable):
        return nonparametric(model.reliability) or nonparametric(
            model.time_to_replace
        )
    if isinstance(model, dict):  # a RepairableRBD component spec
        return any(nonparametric(value) for value in model.values())
    if isinstance(model, (list, tuple)):
        return any(nonparametric(value) for value in model)
    return False


def nonparametric_nodes(models: Dict[Any, Any]) -> List[Any]:
    """The nodes whose models (or component specs) hold a surpyval
    non-parametric fit, in order."""
    return [node for node, model in models.items() if nonparametric(model)]


def refuse_nonparametric(models) -> None:
    """Refuse the nodes whose models (or component specs) hold a surpyval
    non-parametric fit."""
    nodes = nonparametric_nodes(models)
    if nodes:
        raise Refused(
            f"Node(s) {nodes} use a non-parametric fit (Kaplan-Meier or "
            "similar) as a lifetime or repair time, which a diagram does "
            "not take: its curve ends at the data, so the MTTF, B-lives and "
            "long-run values beyond it would be artefacts, and its draws "
            "cannot be paired or streamed in simulations. Fit a parametric "
            "distribution in surpyval (e.g. surpyval.Weibull.fit(times)) and "
            "use that."
        )
