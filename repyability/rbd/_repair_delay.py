"""A component's own delay before its repair starts (``"repair_delay"``,
UC-131 of ``repyability/maintenance/README.md``): a person sent for, a
permit, a part on its way.

After a failure the component is down for the delay and then for the
repair, one after the other. ``time_down`` gives the two as one time, which
every exact and numerical method takes as the component's repair time
(``NonRepairable.time_to_replace``) as it takes any other: by its
distribution, density, quantiles and mean. A simulation draws each from a
stream of its own and adds them (``_streams.Spec.before``), so that a delay
changes no other draw. The diagram keeps them apart
(``RepairableRBD._delays``) for what must tell them apart: the repair crews,
which are asked for once the delay is over, and the kinds of availability
(``_availability_kinds``).

**The sum's distribution.** Each of the two is taken as shares of fixed
times and of a time with a density (``_parts``): a fixed delay, or no delay
for 7 failures in 10. A fixed time before another only shifts it, and two
exponential ones have a closed form, both exact; any other two are
``_two_times``', by quadrature, to about 1e-6 of a chance of 1e-10 or more on
either side. No share is worked out as one less another, so a small chance
keeps its digits on both sides.
"""

import weakref
from functools import cached_property, lru_cache
from types import SimpleNamespace
from typing import Any, List, Tuple

import numpy as np

from ._block_replacement import _values
from ._model_utils import (
    distribution_name,
    has_density,
    is_exponential,
    is_fixed_probability,
    is_mixture,
    life_parameters,
    model_mean,
    never_fails,
)
from ._point_availability import _inverted
from ._two_times import two_times


@lru_cache(maxsize=4096)
def fixed_time(value: float):
    """A time that is always ``value``, as a model: one model a value, so
    that components with one fixed delay are seen to be alike."""
    from surpyval import ExactEventTime

    return ExactEventTime.from_params([value])


def _lengths(model) -> List[Tuple[float, float]]:
    """The fixed times ``model`` is made of, each ``(share, length)``: a
    time that is always the same, or a mixture of such; none for any
    other."""
    if distribution_name(model) == "ExactEventTime":
        return [(1.0, model_mean(model))]
    if is_mixture(model) and model.dist.name == "ExactEventTime":
        lengths = np.ravel(model.params)
        return [(float(w), float(x)) for w, x in zip(model.w, lengths)]
    return []


class _AtOnce:
    """A time of 0: what is left of a fixed time once it is over."""

    @staticmethod
    def ff(x):
        return np.ones(np.shape(x))

    @staticmethod
    def sf(x):
        return np.zeros(np.shape(x))

    df = sf


class _Lasting:
    """The times of ``model`` that are not 0, where a share of them is."""

    def __init__(self, model, none: float, some: float):
        self._model, self._none, self._some = model, none, some

    def ff(self, x):
        return (_values(self._model.ff, x) - self._none) / self._some

    def sf(self, x):
        return _values(self._model.sf, x) / self._some

    def df(self, x):
        return _values(self._model.df, x) / self._some

    def qf(self, p):
        return _values(self._model.qf, self._none + self._some * p)


class _TwoExponentials:
    """An exponential time and then another, of the ``rates`` given, in
    closed form. Their order does not change the sum, so take the slower
    first: by ``x`` it is still going with the chance ``exp(-slow x)``, and
    over with the other going with the chance ``_second(x)``."""

    def __init__(self, *rates: float):
        self._slow, self._fast = sorted(rates)

    def _second(self, x):
        ahead = (self._fast - self._slow) * x
        share = np.divide(
            -np.expm1(-ahead), ahead, out=np.ones(x.shape), where=ahead > 0.0
        )
        return self._slow * x * np.exp(-self._slow * x) * share

    def ff(self, x):
        return -np.expm1(-self._slow * x) - self._second(x)

    def sf(self, x):
        return np.exp(-self._slow * x) + self._second(x)

    def df(self, x):
        return self._fast * self._second(x)


def _parts(model) -> List[Tuple[float, float, Any]]:
    """``model`` as shares of fixed times and of a time with a density,
    each ``(share, fixed, time)``: a time ``fixed`` long, and then
    ``time``."""
    lengths = _lengths(model)
    if lengths:
        return [(share, length, _AtOnce) for share, length in lengths]
    none, some = (
        float(_values(function, np.zeros(1))[0])
        for function in (model.ff, model.sf)
    )
    if none == 0.0:
        return [(1.0, 0.0, model)]
    return [(none, 0.0, _AtOnce), (some, 0.0, _Lasting(model, none, some))]


def _then(first, second):
    """``first`` and then ``second``, each ``_AtOnce`` or a time with a
    density."""
    if first is _AtOnce:
        return second
    if second is _AtOnce:
        return first
    if is_exponential(first) and is_exponential(second):
        (_, (one,)), (_, (other,)) = map(life_parameters, (first, second))
        return _TwoExponentials(one, other)
    return two_times(first, second)


class DelayedRepair:
    """The time down of a component whose repair waits for a delay: the
    ``delay`` and then the ``repair``, both models of a time. Its functions
    are a surpyval model's."""

    #: Its distribution's name, no surpyval distribution's.
    dist = SimpleNamespace(name="DelayedRepair")

    def __init__(self, delay, repair):
        self.delay, self.repair = delay, repair

    @cached_property
    def _shares(self) -> List[Tuple[float, float, Any]]:
        """The sum, as ``_parts`` gives each of the two."""
        return [
            (a * b, x + y, _then(first, second))
            for a, x, first in _parts(self.delay)
            for b, y, second in _parts(self.repair)
        ]

    def _summed(self, name: str, x, before: float):
        """Its shares' functions ``name`` added up, each ``before`` until
        its fixed time is over."""
        x = np.asarray(x, dtype=float)
        total = np.zeros(x.shape)
        for share, fixed, time in self._shares:
            over = x >= fixed
            values = _values(
                getattr(time, name), np.where(over, x, fixed) - fixed
            )
            total = total + share * np.where(over, values, before)
        return total

    def ff(self, x):
        return self._summed("ff", x, 0.0)

    def sf(self, x):
        return self._summed("sf", x, 1.0)

    def df(self, x):
        """The density of its times that are not 0 (as surpyval gives a
        zero-inflated model's)."""
        if any(f > 0.0 and time is _AtOnce for _, f, time in self._shares):
            raise NotImplementedError(
                "A delay and a repair that are both of a fixed length, for "
                "a share of the failures, have no density."
            )
        return self._summed("df", x, 0.0)

    def hf(self, x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.df(x) / self.sf(x)

    def Hf(self, x):
        ended, left = self.ff(x), self.sf(x)
        with np.errstate(divide="ignore"):
            return np.where(ended < 0.5, -np.log1p(-ended), -np.log(left))

    def qf(self, p):
        p = np.asarray(p, dtype=float)
        chances = p.ravel()
        out = np.empty(chances.shape)
        early = chances <= 0.5
        out[early] = _inverted(lambda x: -self.ff(x), -chances[early])
        out[~early] = _inverted(self.sf, 1.0 - chances[~early])
        return out.reshape(p.shape)

    def aged(self, age: float, u: float) -> float:
        """What is left of a time that has lasted ``age``, from the uniform
        ``u``."""
        left = u * np.asarray(self.sf(np.array([age])))
        return max(float(_inverted(self.sf, left)[0]) - age, 0.0)

    def mean(self) -> float:
        return model_mean(self.delay) + model_mean(self.repair)

    def random(self, size) -> np.ndarray:
        return np.asarray(self.delay.random(size)) + np.asarray(
            self.repair.random(size)
        )

    def __repr__(self) -> str:
        return f"DelayedRepair({self.delay!r}, {self.repair!r})"


#: Each pair's time down, while something holds it (it holds the two): the
#: components with one delay and one repair are alike, and share a curve.
_KEPT: "weakref.WeakValueDictionary[Tuple[int, int], Any]" = (
    weakref.WeakValueDictionary()
)


def time_down(delay, repair):
    """How long a component is down after a failure, as one model: the
    ``delay`` and then the ``repair`` (models; no delay is None)."""
    if delay is None:
        return repair
    waits, takes = _lengths(delay), _lengths(repair)
    if waits == [(1.0, 0.0)]:
        return repair
    if takes == [(1.0, 0.0)]:
        return delay
    if len(waits) == len(takes) == 1:
        return fixed_time(waits[0][1] + takes[0][1])
    key = id(delay), id(repair)
    total = _KEPT.get(key)
    if total is None:
        total = _KEPT[key] = DelayedRepair(delay, repair)
    return total


def check(node, delay, repair) -> None:
    """Refuse a ``delay`` and a ``repair`` of component ``node`` whose sum
    is no time: a chance in place of either, one that may never end, or
    one whose distribution cannot be added up."""
    for what, model in (("repair_delay", delay), ("repairability", repair)):
        where = f"Component {node!r}: its {what}"
        if is_fixed_probability(model):
            raise ValueError(
                f"{where} is a probability, not a time, so the time down "
                "with a repair_delay is not known: give a model of the "
                "time, or a number for a fixed one."
            )
        if never_fails(model) > 0.0:
            raise NotImplementedError(
                f"{where} has a share that never ends (lfp_p below 1), so "
                "the component would be down for good after some failures: "
                "give a model of a time that ends."
            )
        if not _lengths(model) and not has_density(model):
            raise NotImplementedError(
                f"{where} is neither a fixed time nor one with a density "
                "(df), so the delay and the repair cannot be added up: "
                "give a surpyval model of the time."
            )
