"""The models an analysis is given, held as its own.

A model can be changed after it is given: ``model.params = ...``, or a write
into that array. What RePyability works out of a model it keeps by the model
object (its rate, its mean, the time its repairs and delays take together),
so it must never see one change. Whatever takes models therefore takes a copy
of each as it is then (``own``), through ``owns_models``: a new diagram gives
the answers of its models as they are when it is built, and one already built
those of the models it was built with.

A model gives the same copy until it changes, so that blocks given one model
share one (one curve, one draw of a fit's parameters), in one diagram or in
several, and a copy is its own: an analysis that builds many diagrams around
one diagram's models copies nothing.
"""

import copy
import functools
import inspect
import threading
import weakref
from typing import Any, Dict, NamedTuple, Optional, TypeVar, cast

import numpy as np
from surpyval import Exponential

#: A class or a function.
_Target = TypeVar("_Target")


class _Entry(NamedTuple):
    """What is kept of a model while it lives."""

    #: The model (weakly).
    model: Any
    #: Its values as they were (``_values``), or None where they are not
    #: looked at again.
    values: Optional[dict]
    #: Its copy as it was then, or None where the model is one itself.
    copy: Any


#: Each model given, and each copy, by its id (a model may have an equality,
#: or no hash, of its own).
_KEPT: Dict[int, _Entry] = {}
#: Two threads given one model take one copy of it.
_LOCK = threading.RLock()

#: The models being looked at (by the thread that has the lock), as a
#: user's object may hold itself.
_LOOKED_AT: set = set()

#: What a fit was fitted to, which its copy shares: no answer about its life
#: is read from it, and it may be long.
_SHARED = ("data", "surv_data")


@functools.lru_cache(maxsize=None)
def _answers() -> frozenset:
    """The attributes in which a surpyval model keeps answers it has worked
    out (its mean), which a change to its parameters leaves as they were
    (SurPyval issue 2404): those that a model has once it is asked and had
    not before. A copy goes without them."""
    model = Exponential.from_params([1.0])
    before = set(vars(model))
    model.mean()
    return frozenset(set(vars(model)) - before)


def _from_surpyval(value: Any) -> bool:
    return type(value).__module__.split(".")[0] == "surpyval"


def _from_repyability(value: Any) -> bool:
    """Whether ``value`` is an object of RePyability's own, or of a class
    made from one that takes models (``owns_models``): it holds copies
    already. (A test's own class stands for a user's.)"""
    where = type(value).__module__.split(".")
    if where[0] == "repyability" and where[1:2] != ["tests"]:
        return True
    return getattr(type(value), "_owns_models", False)


def _is_model(value: Any) -> bool:
    """Whether ``value`` is a model to copy: one of surpyval's (but not a
    distribution or a fitter, which hold no parameters), or an object of a
    user's own class with ``sf`` and ``ff`` (SciPy's distributions, which
    say how uncertain a parameter is, have no ``ff``)."""
    if isinstance(value, type) or not hasattr(value, "__dict__"):
        return False
    if _from_surpyval(value):
        return hasattr(value, "params") or not hasattr(value, "fit")
    return not _from_repyability(value) and all(
        callable(getattr(value, name, None)) for name in ("sf", "ff")
    )


def _public(model: Any) -> Dict[str, Any]:
    """The attributes of ``model`` that are looked at and copied: all of a
    user's own class, and of a surpyval model those it makes public (the
    others are its own working)."""
    if not _from_surpyval(model):
        return vars(model)
    return {
        name: value
        for name, value in vars(model).items()
        if not name.startswith("_") and name not in _SHARED
    }


def _value(value: Any) -> Any:
    """``value`` in a form that a later one can be compared with."""
    if value is None or isinstance(value, (str, int, float, np.generic)):
        # (By its type too: 1 is equal to 1.0 and to True. And not a number
        # is not equal to itself.)
        return type(value), value if value == value else "not a number"
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return value.shape, _value(value.ravel().tolist())
        return value.dtype.str, value.shape, value.tobytes()
    if type(value) is dict:
        return tuple((_value(k), _value(v)) for k, v in value.items())
    if type(value) in (list, tuple):
        return type(value), tuple(_value(v) for v in value)
    # A model held by another: its copy, the same until it changes. Any
    # other object is itself: the copy holds it, so its id stays its own.
    return "object", id(own(value))


def _values(model: Any) -> dict:
    """The values of ``model`` as they are now, to compare with later."""
    return {name: _value(value) for name, value in _public(model).items()}


def _copied(value: Any) -> Any:
    """``value``, its arrays, lists, dicts and models copied."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if type(value) is dict:
        return {k: _copied(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_copied(v) for v in value)
    return own(value)


def _keep(model: Any, values: Optional[dict], own_copy: Any) -> None:
    key = id(model)
    gone = functools.partial(_forget, _KEPT, key)
    _KEPT[key] = _Entry(weakref.ref(model, gone), values, own_copy)


def _forget(kept: Dict[int, _Entry], key: int, _: Any) -> None:
    # (Given the table, as this module's names are gone when Python ends.)
    kept.pop(key, None)


def as_own(model: Any, shown: bool = False) -> Any:
    """``model``, which RePyability has made itself: its own copy. One that
    is ``shown``, as a diagram's, may be changed by whoever reads it, and is
    copied again if it is given then; any other is not looked at again."""
    if _is_model(model):
        with _LOCK:
            try:
                _keep(model, _values(model) if shown else None, None)
            except TypeError:  # not weakly referenced
                pass
    return model


def taken(model: Any) -> Any:
    """``model`` if it is a copy already, and else its copy (``own``): for
    what works a model out, whose caller has looked at it."""
    kept = _KEPT.get(id(model))
    return model if kept is not None and kept.copy is None else own(model)


def own(model: Any) -> Any:
    """A copy of ``model`` as it is now: the same one each time until the
    model changes, and the model itself if it is such a copy. Anything that
    is no model (see ``_is_model``), and a model that cannot be copied or
    weakly referenced, is given back as it is."""
    if not _is_model(model):
        return model
    with _LOCK:
        if id(model) in _LOOKED_AT:
            return model
        _LOOKED_AT.add(id(model))
        try:
            return _own(model)
        finally:
            _LOOKED_AT.discard(id(model))


def _own(model: Any) -> Any:
    """See ``own``: of a model, with the lock."""
    kept = _KEPT.get(id(model))
    if kept is not None and kept.values is None:
        return model
    values = _values(model)
    if kept is not None and kept.values == values:
        return model if kept.copy is None else kept.copy
    try:
        weakref.ref(model)
        out = copy.copy(model)
    except Exception:  # a class of the user's own may raise anything
        return model
    if out is model:
        return model
    # (Not through its attributes' setters, which may work things out.)
    vars(out).update(
        {name: _copied(value) for name, value in _public(model).items()}
    )
    surpyvals = _from_surpyval(model)
    if surpyvals:
        for name in _answers():
            vars(out).pop(name, None)
    # (An object of a user's class may keep answers in any attribute, which
    # are no change of the copy.)
    _keep(out, values if surpyvals else None, None)
    _keep(model, values, out)
    return out


def owned(value: Any) -> Any:
    """``value``, with every model in it, in dicts, lists and tuples of any
    depth, as a copy (``own``)."""
    return _owned(value, {})


def _owned(value: Any, made: dict) -> Any:
    """See ``owned``: ``made`` holds what each container has become, so that
    one given twice is still one."""
    if type(value) not in (dict, list, tuple):
        return own(value)
    if id(value) not in made:
        if type(value) is dict:
            out: Any = {k: _owned(v, made) for k, v in value.items()}
        else:
            out = type(value)(_owned(v, made) for v in value)
        made[id(value)] = out
    return made[id(value)]


def owns_models(target: _Target) -> _Target:
    """A function, or a class (its constructor), given its models as copies
    of its own (``owned``)."""
    of: Any = target
    if inspect.isclass(target):
        of.__init__ = owns_models(of.__init__)
        of._owns_models = True
        return target

    @functools.wraps(of)
    def given(*args, **kwargs):
        made: dict = {}
        return of(
            *[_owned(value, made) for value in args],
            **{name: _owned(value, made) for name, value in kwargs.items()},
        )

    given._owns_models = True  # type: ignore[attr-defined]
    return cast(_Target, given)
