"""How far off a unit's chance of being down may be close to an age.

A unit replaced at an age is followed on a grid, and the units that come to
their age one after another beside it, until each has failed once
(``_on_schedule``). Those that have failed twice are the grid's, which has
them at its points. Two kinds of them come together at an age, and there the
grid puts some a step too soon or too late:

- new units that fail as they are put in, more than once;
- units that failed just before one age and, new again, just before the next.

There are about as many as the square of the chance of failing within a step
(at 0, and up to the age), and they are down for a repair. That is next to
nothing, but so is the whole chance of being down there, at times. ``Ages``
says how much it may be, and ``warn`` warns where it is more of the value
than the accuracy standard allows.
"""

import warnings
from typing import Any, Callable, Dict, NamedTuple, Optional

import numpy as np

from repyability.utils.wrappers import outside_level

#: The share of a value it may be off by, and the value below which that no
#: longer shrinks (``docs/accuracy.md``).
_ALLOWED, _LEAST = 1e-3, 1e-12
#: The most of those units' chance that the grid was seen to put in the wrong
#: place, and the steps to either side of a date that it may.
_WRONG = 0.5
_STEPS = 2.5
#: How many replacements that take time are told apart.
_REPLACED = 8


class Ages(NamedTuple):
    """A unit of the life ``cdf``, replaced at ``age``, first at ``due``, which
    takes ``takes``, always; its repair's survival function ``repair``, and
    ``fixed`` if that is always as long."""

    cdf: Callable
    age: float
    due: float
    takes: float
    repair: Callable
    fixed: Optional[float]

    def off(self, x: np.ndarray, step: float) -> np.ndarray:
        """How far off the chance of being down may be at each ``x``, on a
        grid of ``step``."""
        at = np.array([0.0, step, self.age - step, self.age * (1.0 - 1e-12)])
        none, soon, before, worn = np.asarray(self.cdf(at), dtype=float)
        soon, worn = _WRONG * (soon - none) ** 2, _WRONG * (worn - before) ** 2
        out = np.zeros(len(x))
        turns = int(np.max((x - self.due) / self.age, initial=0.0)) + 1
        most = min(_REPLACED, turns) if self.takes else 0
        # The last of the ages, or one just ahead, by how many before it ended
        # in a replacement and how many in a failure.
        for replaced in range(most + 1):
            first = self.due + replaced * self.takes
            ages = np.floor((x + step - first) / self.age)
            since = x - first - ages * self.age
            # Those that fail as they are put in, once a replacement is over;
            # and those that fail just before the second age or a later one.
            if replaced or not self.takes:
                here = ages >= max(replaced - 1, 0)
                out = np.maximum(out, soon * self._soon(since, step) * here)
            here = ages >= max(replaced, 1)
            out = np.maximum(out, worn * self._late(since, step) * here)
        return out

    def _soon(self, since: np.ndarray, step: float) -> np.ndarray:
        """How much of the units that fail twice as they are put in may be in
        the wrong place, ``since`` they were."""
        near = _STEPS * step
        if self.fixed is None:
            lasting = np.asarray(self.repair(np.array([0.0, step])))
            return 2.0 * float(lasting[0] - lasting[1]) * (since <= step)
        starts = [self.fixed, 2.0 * self.fixed]
        starts += [0.0] if self.fixed < step else []
        ends = since[:, None] - np.array(starts)
        return np.any((ends >= -near) & (ends <= near), axis=1).astype(float)

    def _late(self, since: np.ndarray, step: float) -> np.ndarray:
        """How much of the units that fail twice just before an age may be in
        the wrong place, ``since`` it: one was down before, and is again
        (or once more)."""
        near = _STEPS * step
        if self.fixed is None:
            waits = np.maximum(since - near, 0.0)
            return np.asarray(self.repair(waits), dtype=float)
        again = (since >= self.fixed - near) & (
            since <= 3.0 * self.fixed + near
        )
        return again.astype(float)


def ages(
    cdf: Callable, age: float, due: float, maintenance: tuple, repair: tuple
) -> Optional[Ages]:
    """The ``Ages`` of a unit whose ``maintenance`` and ``repair`` have these
    survival functions and quantiles (None: a maintenance in no time). None,
    if a maintenance takes a time that varies: what comes to an age is then
    spread over it."""
    from ._point_availability import repair_scale

    takes: Optional[float] = 0.0
    lasting = maintenance[0]
    # (One that is said to take 0 takes no time either.)
    if lasting is not None and np.any(lasting(np.zeros(1)) > 0.0):
        takes = repair_scale(*maintenance).fixed
    if takes is None:
        return None
    fixed = repair_scale(*repair).fixed
    return Ages(cdf, age, due, takes, repair[0], fixed)


def unsure(curve: Any, x: np.ndarray, down: np.ndarray) -> np.ndarray:
    """How far off the values ``down`` of a ``curve`` may be at each ``x``: 0
    where that is within the standard."""
    off = curve.ages.off(x, curve.times[1]) * (x <= curve.times[-1])
    return np.where(off > _ALLOWED * np.maximum(down, _LEAST), off, 0.0)


def warn(
    curves: Dict[Any, Any], x: np.ndarray, values: np.ndarray, system: Callable
) -> None:
    """Warn, once, if a value of the system's ``values`` at the times ``x`` may
    be further off than the standard: ``system(failures)`` is what they are
    for its nodes' chances of being down."""
    named = {n: c for n, c in curves.items() if getattr(c, "ages", None)}
    if not named:
        return
    down = {n: curve.down_at(x) for n, curve in curves.items()}
    off = {n: unsure(named[n], x, down[n]) for n in named}
    off = {n: each for n, each in off.items() if each.any()}
    if not off:
        return
    most = {n: np.minimum(down[n] + each, 1.0) for n, each in off.items()}
    most = {**down, **most}
    may = np.asarray(system(most), dtype=float) - values
    over = np.flatnonzero(may > _ALLOWED * np.maximum(values, _LEAST))
    if not len(over):
        return
    worst = over[np.argmax(may[over] / np.maximum(values[over], _LEAST))]
    share = 100.0 * may[worst] / max(values[worst], _LEAST)
    much = (
        f"up to {share:.2g}% of itself"
        if share < 100.0
        else "more than itself"
    )
    listed = ", ".join(repr(node) for node in off)
    warnings.warn(
        f"The probability of being down at {x[worst]:g} may be off by "
        f"{much} ({len(over)} of the times asked for "
        "may be off by more than 0.1%): it is just by a replacement age of "
        f"component(s) {listed}, where the few units that have failed twice "
        "by then are not followed as closely as the rest. Ask for a time a "
        "little further from the age, or for the mean over a longer window "
        "(mission_unavailability()), which this hardly moves.",
        UserWarning,
        stacklevel=outside_level(),
    )
