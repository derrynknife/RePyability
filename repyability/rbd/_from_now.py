"""A diagram that is not repaired, from now: each component's life from
its state, or held working or failed, and the system's reliability,
probability of failing and mean life over them
(``NonRepairableRBD._from_now`` builds it).

With nothing known of its components it is the diagram as new, so ``mean``
and ``qf``, the condition-based methods, and each draw of the ones over
uncertain lives, are worked out here alike.
"""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from repyability.utils.wrappers import (
    conditional_failure,
    conditional_survival,
    outside_level,
)

from ._mean_lifetime import mean_lifetime, model_kinks, model_knots
from ._measures import invert_life, invert_reliability
from ._model_utils import model_ff
from ._overrides import life_now

#: A time is warned about where the rounding of the ages may move the
#: system's chance of failing by it by more than this share of itself.
_ROUNDING = 1e-4


class LifeLeft:
    """What is left of the life of ``node``'s unit in service now, in its
    ``state`` (alive): its own life (from its level, or its own model; see
    ``_overrides.life_now``), or ``own_model``, the node's, past its age;
    and none at all where it fails to start."""

    def __init__(self, node, own_model, state):
        # A joint model's unit and a life from a level are from now already
        # (no age).
        self.life, self.age = life_now(node, own_model, state)
        self.starts = state.start_probability

    def sf(self, x) -> np.ndarray:
        """The chance of working still at the times ``x`` from now."""
        return self.starts * np.atleast_1d(
            self.life.sf(x)
            if self.age is None
            else conditional_survival(self.life, x, self.age)
        )

    def ff(self, x) -> np.ndarray:
        """The chance of having failed by ``x``, worked out as itself."""
        gone = np.atleast_1d(
            model_ff(self.life, x)
            if self.age is None
            else conditional_failure(self.life, x, self.age)
        )
        return (1.0 - self.starts) + self.starts * gone

    def median(self) -> np.ndarray:
        """The time by which half of such units have failed, for the scale
        of what is left, which can be far below the life's own; none for
        one that more than half never fail, or do at once."""
        try:
            half = invert_reliability(lambda t: self.sf(t).item(), 0.5)
            return np.array([half])
        except ValueError:
            return np.empty(0)

    def at_least(self, x) -> np.ndarray:
        """The least that its chance of failing by ``x`` may be for the
        rounding in it: that chance comes from the change of its cumulative
        hazard since its age, which is told only to within what the hazard
        there, and the age itself, are rounded by."""
        if not self.age or not hasattr(self.life, "Hf"):
            return self.ff(x)
        ages = np.append(
            [self.age, np.nextafter(self.age, np.inf)], self.age + x
        )
        with np.errstate(all="ignore"):
            used, next_used, *later = np.ravel(self.life.Hf(ages))
            rounding = max(next_used - used, np.finfo(float).eps * used)
            surely = -np.expm1(-np.maximum(later - used - rounding, 0.0))
        return (1.0 - self.starts) + self.starts * surely


class FromNow:
    """``rbd`` with its components' ``lives`` from now, by node; ``models``
    are theirs as new, and ``groups`` stand in for its common-cause groups
    if given. ``method`` is ``sf``'s."""

    def __init__(
        self,
        rbd,
        models: Dict[Any, Any],
        lives: Dict[Any, Any],
        groups: Optional[list] = None,
        method: str = "p",
    ):
        self.rbd, self.models, self.lives = rbd, models, lives
        self.groups, self.method = groups, method

    def probabilities(self, x: np.ndarray) -> Dict[Any, Any]:
        """Each node's chance of working at the times ``x``."""
        return {
            node: np.broadcast_to(np.asarray(life.sf(x), float), x.shape)
            for node, life in self.lives.items()
        }

    def failures(self, x: np.ndarray) -> Dict[Any, Any]:
        """Each node's chance of having failed by the times ``x``."""
        return {
            node: np.broadcast_to(
                np.asarray(model_ff(life, x), float), x.shape
            )
            for node, life in self.lives.items()
        }

    def sf(self, t):
        """The system's reliability at the time/s ``t`` from now."""
        x = np.atleast_1d(np.asarray(t, dtype=float))
        p = self.probabilities(x)
        # From one age, each cause of a common-cause group has its share of
        # the members' cumulative hazard from then on: the split at these.
        works = (
            self.rbd._ccf_system_probability(
                p, (), (), self.method, self.groups
            )
            if self.rbd.ccf_groups
            else self.rbd.system_probability(p, method=self.method)
        )
        return _like(t, works)

    def ff(self, t):
        """The system's probability of having failed by ``t``, worked out
        as itself, so that a small one keeps its precision."""
        x = np.atleast_1d(np.asarray(t, dtype=float))
        return _like(t, self._fails(self.probabilities(x), self.failures(x)))

    def _fails(self, p: Dict[Any, Any], q: Dict[Any, Any]) -> np.ndarray:
        """The system's probability of failing, at its nodes' of working
        ``p`` and of failing ``q``."""
        if self.rbd.ccf_groups:
            return self.rbd._ccf_system_pair(p, q, (), (), self.groups)[1]
        return self.rbd._system_unreliability(p, q)

    def mean(self) -> float:
        """The system's mean life from now, the area under ``sf``: ``inf``
        if it may never fail."""
        knots: List[np.ndarray] = []
        kinks: List[np.ndarray] = []
        for node, model in self.models.items():
            knots.append(model_knots(model))
            kinks.append(model_kinks(model))
            left = self.lives[node]
            if isinstance(left, LifeLeft):
                own, bends = model_knots(left.life), model_kinks(left.life)
                age = left.age or 0.0
                knots += [own, own - age, left.median()]
                kinks += [bends, bends - age]
        return self._told(mean_lifetime(self.sf, knots, kinks))

    def time_to(self, target, upper_bound: Optional[float] = None):
        """The time from now at which ``sf`` falls to ``target`` (each
        target's, for an array)."""
        return self._told(invert_reliability(self.sf, target, upper_bound))

    def qf(self, shares: np.ndarray) -> np.ndarray:
        """The times from now by which the ``shares``, each in [0, 1], have
        failed."""
        out = np.empty_like(shares)
        at_start = self.ff(0.0)
        out[shares <= at_start] = 0.0
        out[shares == 1.0] = np.inf
        todo = (shares > at_start) & (shares < 1.0)
        if np.any(todo):
            out[todo] = self._told(invert_life(self.sf, self.ff, shares[todo]))
        return out

    def _told(self, times):
        """``times``, warning where the rounding of what is left to the
        components of an age may move the soonest of them."""
        aged = [
            node
            for node, life in self.lives.items()
            if isinstance(life, LifeLeft) and life.age
        ]
        soonest = float(np.min(times))
        if not aged or not 0.0 < soonest < np.inf:
            return times
        x = np.array([soonest])
        p, q = self.probabilities(x), self.failures(x)
        fails = self._fails(p, q)
        for node in aged:
            q[node] = self.lives[node].at_least(x)
            p[node] = 1.0 - q[node]
        if self._fails(p, q) < (1.0 - _ROUNDING) * fails:
            warnings.warn(
                f"The time {soonest:g} from now is so short beside the ages "
                f"of the components {aged!r}, or an age is so far "
                "past the life its model gives, that rounding may leave it "
                "less accurate. Check the ages, and that they are in the "
                "models' unit of time.",
                RuntimeWarning,
                stacklevel=outside_level(),
            )
        return times


def _like(t, values):
    """``values``, one a time, as a float for a single time ``t``."""
    values = np.asarray(values, dtype=float)
    return values if np.ndim(t) else values.item()
