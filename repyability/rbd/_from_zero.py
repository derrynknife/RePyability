"""A life that can end before 0, cut there.

A surpyval model may give some of its probability to times below 0: one
with a negative offset (``gamma``), or a distribution over the whole line
(a Normal). surpyval keeps those times: they are drawn and averaged in as
they are. A unit cannot fail before it is put in, so as a life each of
them is a unit dead on arrival, with the chance ``F(0)`` that the model
gives it (its share ``f0`` dead on arrival with it), and as a repair, a
task or a test it takes no time. ``from_zero`` gives the model cut so: the
same model, saved and rebuilt as it was, whose draws, quantiles and mean
are those of ``max(T, 0)``, and which has none failed before 0. From 0 on
its functions are the model's own.
"""

import copy
import weakref
from functools import lru_cache
from inspect import signature
from typing import Any, Tuple

import numpy as np
from surpyval import MixtureModel, Parametric

from repyability.utils.own_models import as_own, taken

#: The quantiles that the mean's integral is split at.
_KNOTS = np.array([1e-6, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
_KNOTS = np.concatenate([_KNOTS, 1.0 - np.array([1e-3, 1e-6, 1e-9, 1e-12])])


#: The most units dead on arrival, of those that fail within an interval,
#: that a solver whose values do not cover them may leave out: a tenth of
#: the accuracy standard's 0.1%.
_NEGLIGIBLE = 1e-4


def _given_dead(life: Any) -> float:
    """The share dead on arrival that a surpyval ``life`` is given."""
    return float(getattr(life, "f0", 0.0) or 0.0)


def some_before_zero(life: Any, interval: float) -> bool:
    """Whether some units of a surpyval ``life`` would end before 0, for a
    solver that does not cover them: not where they are next to none of the
    units that fail within the ``interval`` (a Normal life far from 0)."""
    if not isinstance(life, _FromZero):
        return False
    dead, fails = np.ravel(life.ff(np.array([0.0, interval])))
    return bool(dead - _given_dead(life) > _NEGLIGIBLE * fails)


def some_dead(life: Any, interval: float) -> bool:
    """Whether some units of a surpyval ``life`` are dead on arrival, for a
    solver that does not cover them: a share ``f0``, or those that would end
    before 0 (``some_before_zero``)."""
    return _given_dead(life) > 0.0 or some_before_zero(life, interval)


def mean_from_zero(life: Any) -> float:
    """The mean of a life cut at 0: the integral of its survival function
    from there (infinite where some units never fail)."""
    from ._mean_lifetime import mean_lifetime

    if float(np.ravel(life.sf(np.array([np.inf])))[0]) > 0.0:
        return np.inf
    return mean_lifetime(life.sf, life.qf(_KNOTS))


class _FromZero:
    """What differs of a surpyval model once it is cut at 0. The cut
    model's class is this one before the model's own (``_cut_class``)."""

    #: The model's own class.
    _whole: Any = None

    def _before(self, name: str, x: Any, value: float, **how: Any) -> Any:
        """The model's own function ``name``, but ``value`` before 0."""
        out = getattr(super(), name)(x, **how)
        x = np.asarray(x, dtype=float)
        return np.where(x < 0.0, value, out)[()] if np.any(x < 0.0) else out

    def sf(self, x):
        return self._before("sf", x, 1.0)

    def ff(self, x):
        return self._before("ff", x, 0.0)

    def Hf(self, x):
        return self._before("Hf", x, 0.0)

    def hf(self, x):
        return self._before("hf", x, 0.0)

    def df(self, x, continuous=False):
        # (Only a model with a share f0 takes ``continuous``: it leaves that
        # share out of the density at 0.)
        takes = "continuous" in signature(self._whole.df).parameters
        how = {"continuous": continuous} if takes else {}
        return self._before("df", x, 0.0, **how)

    def qf(self, p):
        return np.maximum(super().qf(p), 0.0)  # type: ignore[misc]

    def random(self, size, *args, **kwargs):
        drawn = super().random(size, *args, **kwargs)  # type: ignore[misc]
        return np.maximum(drawn, 0.0)

    def mean(self) -> float:
        """The mean of the life cut at 0 (``mean_from_zero``)."""
        if "_mean_from_zero" not in self.__dict__:
            self._mean_from_zero = mean_from_zero(self)
        return self._mean_from_zero

    def __reduce__(self):
        # Its class is made as it is needed: a worker process cuts the
        # model again.
        whole = copy.copy(self.__dict__)
        whole.pop("_mean_from_zero", None)
        return _again, (self._whole, whole)


class _InverseFromZero(_FromZero):
    """The same, of a model with an inverse survival function."""

    def isf(self, s):
        return np.maximum(super().isf(s), 0.0)  # type: ignore[misc]


@lru_cache(maxsize=None)
def _cut_class(cls: type) -> type:
    """The class of a cut model of class ``cls``, by the same name."""
    first = _InverseFromZero if hasattr(cls, "isf") else _FromZero
    return type(
        cls.__name__,
        (first, cls),
        {"_whole": cls, "__module__": cls.__module__, "__doc__": cls.__doc__},
    )


def _again(cls: type, state: dict) -> Any:
    """A cut model of class ``cls`` from its ``state``."""
    kind: Any = _cut_class(cls)
    cut = kind.__new__(kind)
    cut.__dict__.update(state)
    return cut


class Working:
    """The life of the units of a ``life`` (cut at 0, if it may end before)
    that work as they are put in: its own, given that it does not end by 0,
    which leaves out the share ``dead`` on arrival."""

    def __init__(self, life: Any):
        from ._model_utils import never_fails

        self.life = life
        self.dead = float(np.ravel(life.ff(np.zeros(1)))[0])
        #: The share of them that never fail.
        self.never_fails = float(never_fails(life)) / (1.0 - self.dead)

    def sf(self, x):
        return np.asarray(self.life.sf(x), dtype=float) / (1.0 - self.dead)

    def ff(self, x):
        failed = np.asarray(self.life.ff(x), dtype=float) - self.dead
        return np.maximum(failed, 0.0) / (1.0 - self.dead)

    def df(self, x):
        from ._measures import density

        x = np.asarray(x, dtype=float)
        # (Its own but for those dead on arrival, which it may give at 0.)
        own = density(self.life, x.ravel()).reshape(x.shape)
        return own / (1.0 - self.dead)

    def hf(self, x):
        return self.life.hf(x)

    def Hf(self, x):
        by_0 = float(np.ravel(self.life.Hf(np.zeros(1)))[0])
        return np.asarray(self.life.Hf(x), dtype=float) - by_0

    def qf(self, p):
        p = np.asarray(p, dtype=float)
        return self.life.qf(self.dead + (1.0 - self.dead) * p)

    def mean(self) -> float:
        return float(self.life.mean()) / (1.0 - self.dead)


def working(life: Any) -> Tuple[Any, float]:
    """The life of the units of a surpyval ``life`` that work as they are put
    in (``Working``), and the share of the others, dead on arrival: the
    ``life`` and 0, if it has none."""
    from ._model_utils import before_nudge, nudged

    if not (_given_dead(life) or isinstance(life, _FromZero)):
        return life, 0.0
    alive, was = Working(life), before_nudge(life)
    if was is not life:
        alive = nudged(alive, working(was)[0])
    return alive, alive.dead


#: The cut model of each model given that needs one, while it lives.
_CUT: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


def _ends_before_zero(dist, params, offset: float) -> bool:
    """Whether a time of ``dist`` at ``params``, ``offset`` on, may be
    below 0."""
    with np.errstate(all="ignore"):
        lowest = offset + float(np.ravel(dist.qf(0.0, *params))[0])
        if not lowest < 0.0:
            return False
        return float(np.ravel(dist.ff(0.0 - offset, *params))[0]) > 0.0


def _may_end_before_zero(model: Any) -> bool:
    """Whether ``model`` is a surpyval model of a time that may be below
    0 (a count, or a probability of failing, is none)."""
    from ._model_utils import by_functions, is_fixed_probability

    if not type(model).__module__.startswith("surpyval."):
        return False
    if isinstance(model, (Parametric, MixtureModel)):
        if is_fixed_probability(model) or getattr(
            model.dist, "discrete", False
        ):
            return False
        if isinstance(model, Parametric):
            return _ends_before_zero(
                model.dist, model.params, float(model.gamma or 0.0)
            )
        return any(
            _ends_before_zero(model.dist, row, 0.0)
            for row in np.atleast_2d(model.params)
        )
    if not by_functions(model):
        return False
    with np.errstate(all="ignore"):
        lowest = float(np.ravel(model.qf(np.array([0.0])))[0])
        return lowest < 0.0 < float(np.ravel(model.ff(np.zeros(1)))[0])


def from_zero(model: Any) -> Any:
    """``model``, but one that may end before 0 cut there (see the
    module): the same cut model each time for the same model, so that
    blocks given one model share one. Either is a copy of the analysis's own
    (``own_models.taken``)."""
    model = taken(model)
    if isinstance(model, _FromZero) or not _may_end_before_zero(model):
        return model
    if model not in _CUT:
        _CUT[model] = as_own(_again(type(model), model.__dict__), shown=True)
    return _CUT[model]
