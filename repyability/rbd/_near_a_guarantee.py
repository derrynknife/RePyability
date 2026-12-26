"""Whether a tested unit is followed closely where a guaranteed life ends.

A unit put into service after a test that found the one before it failed may
first fail its guaranteed life later. Where its tests or its repairs take a
time that varies it is followed on its grid (``_hidden_tests``; else by its
age, ``_PutInLater``), which puts it in, and what its tests keep it off line
for, a part of a step too soon or too late. From when it may first fail its
failures may rise at once, and for some hours that tells.

How much is seen, not reckoned: values asked for at given times are worked
out by ``checked``, which notes the tested units whose curves are read near
such a time, in a nested diagram or beside others' crews and shared causes
too. If there are any, the values are worked out once more with those units on
a grid of a quarter of the step, and where the two differ by more than half of
what the accuracy standard allows it says so: half, as the finer grid is off
by a part of what the other is.
"""

import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

import numpy as np

from repyability.utils.wrappers import outside_level

from ._model_utils import is_nudging

if TYPE_CHECKING:
    from ._hidden_tests import TestedCurve

#: The share of a value that the two may differ by, and the value below which
#: that no longer shrinks (``docs/accuracy.md``).
_ALLOWED, _LEAST = 0.5e-3, 1e-12
#: How many steps past such a time the grid may tell.
_STEPS = 3.0


class _Watch:
    """The tested units' curves that values are worked out from: those read
    near such a time, each with the last time it is read at (``near``, by its
    id), and then the closer ones that stand for them (``closer``)."""

    def __init__(self) -> None:
        self.near: Dict[int, Tuple["TestedCurve", float]] = {}
        self.last: Dict[int, float] = {}
        self.closer: Optional[Dict[int, "TestedCurve"]] = None

    @contextmanager
    def on(self):
        """While it watches."""
        token = _WATCH.set(self)
        try:
            yield
        finally:
            _WATCH.reset(token)

    def follow_closer(self) -> bool:
        """Follows those noted closer from now on; whether any can be."""
        self.closer = {}
        for key, (curve, last) in self.near.items():
            assert curve.closer is not None
            try:
                self.closer[key] = curve.closer(last)
            except NotImplementedError:
                continue  # (A finer grid is past what can be followed.)
        return bool(self.closer)


#: The watch, while values are worked out by ``checked``.
_WATCH: ContextVar[Optional[_Watch]] = ContextVar("watch", default=None)


def instead(curve: "TestedCurve", x: np.ndarray) -> Optional["TestedCurve"]:
    """The curve to read a tested unit's values at the times ``x`` from in
    place of its own ``curve``, if it is followed closer."""
    watch = _WATCH.get()
    if watch is None or curve.closer is None or not np.size(x):
        return None
    if watch.closer is not None:
        return watch.closer.get(id(curve))
    times, key = np.ravel(x), id(curve)
    last = max(float(times.max()), watch.last.get(key, 0.0))
    watch.last[key] = last
    if key in watch.near or near(curve, times).any():
        watch.near[key] = curve, last
    return None


def near(curve: "TestedCurve", x: np.ndarray) -> np.ndarray:
    """Which of the times ``x`` are just after units put in later, not followed
    by their age, may come to where their life starts to fail, or has failed
    by."""
    from ._hidden_tests import _comes_to

    setup, T = curve.setup, curve.interval
    out = np.zeros(len(x), dtype=bool)
    margin = _STEPS * setup.h
    varies = setup.test.tail()
    if setup.test.fixed is not None:
        varies = 0.0
    # The units put in after each test that finds a failure: as far after
    # each test as after any other.
    restart = setup.restart
    lag = next(n for n in range(restart.lags) if len(restart.starts(n)))
    soonest = lag * T + float(restart.starts(lag)[0])
    late = setup.test.tail() + setup.fix.tail() - soonest
    dates, passed = _comes_to(setup, T, soonest, lag, 0.0)
    if restart.atom is not None:
        dates = dates[:0]  # (Their ages are known.)
    for edge, tests in zip(dates, passed):
        since = x - (curve.first + edge)
        after = np.mod(since + margin, T)
        out |= (since >= -margin) & (
            after <= late + (tests - lag) * varies + 2.0 * margin
        )
    # And the one that the unit in a repair at 0 is replaced by, if when is
    # not known.
    if curve.own is None:
        for edge in curve.own_edges:
            out |= (x >= edge - margin) & (x <= edge + late + margin)
    return out


def checked(
    work: Callable[[], Any],
    x: np.ndarray,
    what: str,
    least: Callable[[], Any] = lambda: _LEAST,
):
    """What ``work()`` gives: the values at the times ``x`` of ``what``, or
    those of its parts, which add up to it (a dict). It warns, once, if one is
    further off than the standard for units that are not followed closely
    there; ``least()`` is the size below which a value is measured against
    that."""
    if is_nudging():
        return work()  # (Each of a slope's values would be worked out twice.)
    watch = _Watch()
    with watch.on():
        values = work()
    if not watch.near or not watch.follow_closer():
        return values
    with watch.on():
        closer = _rows(work())
    given = _rows(values)
    size = np.maximum(np.abs(given), least())
    with np.errstate(invalid="ignore"):
        off = np.abs(closer - given) / size
    # (None where neither is known, or both are without end.)
    off = np.max(np.where(np.isnan(off), 0.0, off), axis=0, initial=0.0)
    over = np.flatnonzero(off > _ALLOWED)
    if len(over):
        worst = over[np.argmax(off[over])]
        nodes = [curve.setup.node for curve, _ in watch.near.values()]
        listed = ", ".join(repr(node) for node in dict.fromkeys(nodes))
        warnings.warn(
            f"The {what} at {np.ravel(x)[worst]:g} may be off by "
            f"{min(100.0 * off[worst], 100.0):.2g}% of itself or more "
            f"({len(over)} of the times asked for may be off by about 0.1% "
            "or more): "
            "it is soon after the guaranteed life of a unit of component(s) "
            f"{listed} put in after a test may end, where its failures are "
            "not followed as closely as the rest, nor is the difference of "
            "two counts of expected_events() so close together. Ask for a "
            "time some hours later, or for the mean over a longer window "
            "(mission_unavailability()), which this hardly moves.",
            UserWarning,
            stacklevel=outside_level(),
        )
    return values


def _rows(values) -> np.ndarray:
    """The ``values`` of ``checked``, a row each: the sum of a system's by
    its parts, and each part's."""
    if not isinstance(values, dict):
        return np.asarray(values, dtype=float).reshape(1, -1)
    parts = np.array(list(values.values()), dtype=float)
    return np.vstack([parts.sum(axis=0, keepdims=True), parts])
