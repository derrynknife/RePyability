"""Whether a tested unit is followed closely where a guaranteed life ends.

A unit put into service after a test that found the one before it failed may
first fail its guaranteed life later. It is followed on its grid
(``_hidden_tests``), which puts it in, and what its tests keep it off line
for, a part of a step too soon or too late. From when it may first fail its
failures may rise at once, and for some hours that tells.

How much is seen, not reckoned: the values asked for near such a time are
worked out on a grid of a quarter of the step too, and where the two differ by
more than half of what the accuracy standard allows, ``warn`` says so: half,
as the finer grid is off by a part of what the other is.
"""

import warnings
from typing import Any, Callable, Dict

import numpy as np

from repyability.utils.wrappers import outside_level

from ._hidden_tests import TestedCurve, _comes_to
from ._model_utils import is_nudging

#: The share of a value that the two may differ by, and the value below which
#: that no longer shrinks (``docs/accuracy.md``).
_ALLOWED, _LEAST = 0.5e-3, 1e-12
#: How many steps past such a time the grid may tell.
_STEPS = 3.0


def near(curve: TestedCurve, x: np.ndarray) -> np.ndarray:
    """Which of the times ``x`` are just after units put in later may come to
    where their life starts to fail, or has failed by."""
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
    for edge, tests in zip(*_comes_to(setup, T, soonest, lag, 0.0)):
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


def warn(
    curves: Dict[Any, Any],
    x: np.ndarray,
    values: np.ndarray,
    system: Callable,
    what: str,
) -> None:
    """Warn, once, if one of the system's ``values`` at the times ``x``, of
    ``what``, is further off than the standard for units that are not followed
    closely there: ``system(curves, x)`` is what they are for its nodes'
    ``curves``."""
    if is_nudging():
        return  # (Each of a slope's values would be worked out twice.)
    close = np.zeros(len(x), dtype=bool)
    finer: Dict[int, Any] = {}
    named = []
    for node, curve in curves.items():
        if not isinstance(curve, TestedCurve) or curve.closer is None:
            continue
        by_node = near(curve, x)
        if not by_node.any():
            continue
        if id(curve) not in finer:
            try:
                finer[id(curve)] = curve.closer(float(x[by_node].max()))
            except NotImplementedError:
                continue  # (A finer grid is past what can be followed.)
        close |= by_node
        named.append(node)
    if not named:
        return
    at = x[close]
    # (A curve is followed to the last time that it is asked for.)
    with_finer = {n: finer.get(id(c), c) for n, c in curves.items()}
    off = np.abs(system(with_finer, at) - values[close])
    least = np.maximum(values[close], _LEAST)
    over = np.flatnonzero(off > _ALLOWED * least)
    if not len(over):
        return
    worst = over[np.argmax(off[over] / least[over])]
    listed = ", ".join(repr(node) for node in named)
    warnings.warn(
        f"The {what} at {at[worst]:g} may be off by "
        f"{100.0 * off[worst] / least[worst]:.2g}% of itself or more "
        f"({len(over)} of the times asked for may be off by about 0.1% or "
        "more): "
        "it is soon after the guaranteed life of a unit of component(s) "
        f"{listed} put in after a test may end, where its failures are not "
        "followed as closely as the rest, nor is the difference of two "
        "counts of expected_events() so close together. Ask for a time some "
        "hours later, or for the mean over a longer window "
        "(mission_unavailability()), which this hardly moves.",
        UserWarning,
        stacklevel=outside_level(),
    )
